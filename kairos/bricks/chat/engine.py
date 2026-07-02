class ChatEngine:
    """Orchestrate a turn: guardrails -> intent -> retrieve -> build prompt (summary+history+context) -> LLM -> guardrails -> memory update."""

    def __init__(self, llm, embed, retrieve, memory, guardrails, intent=None,
                 system_prompt="You are a helpful assistant.", top_k=4, history_window=10, **_):
        self.llm = llm
        self.embed = embed
        self.retrieve = retrieve
        self.memory = memory
        self.guardrails = guardrails
        self.intent = intent
        self.system_prompt = system_prompt
        self.top_k = top_k
        self.history_window = history_window

    def turn(self, conversation_id, message):
        pre = self.guardrails.pre_filter(message)
        if pre["banned"]:
            return {"reply": "I can't help with that topic.", "citations": [], "flagged": True}
        message = pre["text"]

        topic, confidence = None, 1.0
        if self.intent:
            result = self.intent.classify(message)
            topic, confidence = result["topic"], result["confidence"]
            if confidence < self.guardrails.min_confidence:
                return {"reply": "I'm not confident I understood — could you rephrase?",
                        "citations": [], "topic": topic, "flagged": True}

        query_vec = self.embed.embed([message])[0]
        chunks = self.retrieve.search(query_vec, top_k=self.top_k)
        context = "\n\n".join(f"[{i + 1}] {c['content']}" for i, c in enumerate(chunks))
        citations = [{"source": c["source"], "score": float(c["score"])} for c in chunks]

        summary = self.memory.get_summary(conversation_id)
        history = self.memory.get_history(conversation_id, self.history_window)

        system = self.system_prompt
        if summary:
            system += f"\n\nConversation summary so far:\n{summary}"
        if context:
            system += f"\n\nRelevant context (cite as [n]):\n{context}"

        messages = [{"role": "system", "content": system}]
        messages += [{"role": h["role"], "content": h["content"]} for h in history]
        messages.append({"role": "user", "content": message})

        result = self.llm.chat(messages)
        post = self.guardrails.post_filter(result["text"], confidence)

        self.memory.append(conversation_id, "user", message)
        self.memory.append(conversation_id, "assistant", post["text"])

        return {"reply": post["text"], "citations": citations, "topic": topic, "flagged": post["flagged"]}
