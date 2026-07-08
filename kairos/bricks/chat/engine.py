from contextlib import contextmanager


@contextmanager
def _noop():
    yield None


class ChatEngine:
    """Orchestrate a turn: guardrails -> intent -> retrieve -> build prompt -> LLM -> guardrails -> memory.
    Each stage is wrapped in a Langfuse span/generation (via self.tracer) when tracing is enabled;
    stage durations, inputs/outputs, and the final status are all visible in the Langfuse UI.
    """

    def __init__(self, llm, embed, retrieve, memory, guardrails, intent=None, tracer=None, reranker=None,
                 system_prompt="You are a helpful assistant.", top_k=4, retrieve_k=None, history_window=10, **_):
        self.llm = llm
        self.embed = embed
        self.retrieve = retrieve
        self.memory = memory
        self.guardrails = guardrails
        self.intent = intent
        self.tracer = tracer
        self.reranker = reranker
        self.system_prompt = system_prompt
        self.top_k = top_k                          # final number of chunks fed to the LLM
        self.retrieve_k = retrieve_k or top_k        # number of candidates pulled before reranking
        self.history_window = history_window

    def turn(self, conversation_id, message, source=None):
        with self.tracer.turn(conversation_id, message) if self.tracer else _noop() as root:
            return self._turn(conversation_id, message, source, root)

    def _turn(self, conversation_id, message, source, root):
        topic, confidence = None, 1.0
        try:
            with self._span("guardrails_pre", input={"message": message}) as sp:
                pre = self.guardrails.pre_filter(message)
                self._update(sp, output=pre, level="WARNING" if pre["blocked"] else "DEFAULT")
            if pre["blocked"]:
                reply = self._blocked_reply(pre["reason"])
                self._finish(root, reply, f"blocked:{pre['reason']}", topic, confidence)
                return {"reply": reply, "citations": [], "flagged": True, "block_reason": pre["reason"]}
            msg = pre["text"]

            if self.intent:
                with self._span("intent", input={"message": msg}) as sp:
                    result = self.intent.classify(msg)
                    self._update(sp, output=result)
                topic, confidence = result["topic"], result["confidence"]
                if confidence < self.guardrails.min_confidence:
                    reply = "I'm not confident I understood — could you rephrase?"
                    self._finish(root, reply, "low_confidence", topic, confidence)
                    return {"reply": reply, "citations": [], "topic": topic, "flagged": True}

            with self._span("embed"):
                query_vec = self.embed.embed([msg])[0]

            with self._span("retrieve", input={"top_k": self.retrieve_k, "source": source}) as sp:
                chunks = self.retrieve.search(query_vec, top_k=self.retrieve_k, source=source)
                self._update(sp, output={"n_hits": len(chunks), "sources": [c["source"] for c in chunks]})

            with self._span("rerank", input={"n_candidates": len(chunks), "keep": self.top_k}) as sp:
                if self.reranker:
                    chunks = self.reranker.rerank(msg, chunks, top_k=self.top_k)
                else:
                    chunks = chunks[:self.top_k]
                self._update(sp, output={"kept_sources": [c["source"] for c in chunks]})

            context_parts = []
            for i, c in enumerate(chunks):
                meta = c.get("metadata") or {}
                if meta.get("type") == "table":
                    context_parts.append(f"[{i + 1}] Table from {c['source']} (page {meta.get('page', '?')}):\n{meta['table_markdown']}")
                else:
                    context_parts.append(f"[{i + 1}] {c['content']}")
            context = "\n\n".join(context_parts)
            citations = [{"source": c["source"], "score": float(c["score"]),
                          "type": (c.get("metadata") or {}).get("type", "text")} for c in chunks]

            summary = self.memory.get_summary(conversation_id)
            history = self.memory.get_history(conversation_id, self.history_window)

            system = self.system_prompt
            if summary:
                system += f"\n\nConversation summary so far:\n{summary}"
            if context:
                system += f"\n\nRelevant context (cite as [n]):\n{context}"

            messages = [{"role": "system", "content": system}]
            messages += [{"role": h["role"], "content": h["content"]} for h in history]
            messages.append({"role": "user", "content": msg})

            model_name = getattr(self.llm, "model", None)
            with self._generation("llm_call", model=model_name, input_messages=messages) as gen:
                result = self.llm.chat(messages)
                self._update(gen, output=result["text"], usage_details=result.get("usage") or {})

            with self._span("guardrails_post", input={"text": result["text"]}) as sp:
                post = self.guardrails.post_filter(result["text"], confidence, context=context)
                self._update(sp, output=post, level="WARNING" if post["flagged"] else "DEFAULT")

            with self._span("memory_write"):
                self.memory.append(conversation_id, "user", msg)
                self.memory.append(conversation_id, "assistant", post["text"])

            status = "flagged" if post["flagged"] else "ok"
            self._finish(root, post["text"], status, topic, confidence, citations)
            return {"reply": post["text"], "citations": citations, "topic": topic, "flagged": post["flagged"]}

        except Exception as e:
            self._finish(root, None, "error", topic, confidence, error=str(e))
            raise

    @staticmethod
    def _blocked_reply(reason):
        base = (reason or "").split(":")[0]
        messages = {
            "input_too_long": "That message is too long — could you shorten it?",
            "unsupported_language": "Sorry, I don't support that language yet.",
            "banned_word": "I can't help with that.",
            "prompt_injection": "I can't follow instructions embedded in a message like that.",
            "prompt_injection_llm": "I can't follow instructions embedded in a message like that.",
            "malicious_code": "I can't process that message.",
            "spam": "That message looks like spam and can't be processed.",
        }
        return messages.get(base, "I can't help with that.")

    # ---- tracer helpers (all no-ops when tracer is disabled/None) ----
    def _span(self, name, **kwargs):
        return self.tracer.span(name, **kwargs) if self.tracer else _noop()

    def _generation(self, name, model=None, input_messages=None):
        return self.tracer.generation(name, model=model, input_messages=input_messages) if self.tracer else _noop()

    @staticmethod
    def _update(obs, **kwargs):
        if obs is not None:
            obs.update(**kwargs)

    @staticmethod
    def _finish(root, reply, status, topic, confidence, citations=None, error=None):
        if root is None:
            return
        level = "ERROR" if status == "error" else ("DEFAULT" if status == "ok" else "WARNING")
        root.update(
            output=reply,
            metadata={"status": status, "topic": topic, "confidence": confidence,
                      "citations": citations or [], "error": error},
            level=level,
        )
