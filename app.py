import os
from dotenv import load_dotenv
load_dotenv()

import os
import yaml
from flask import Flask, request, jsonify, send_from_directory

from kairos.bricks.llm import llm_registry
from kairos.bricks.embed import embed_registry
from kairos.bricks.retrieve import retrieve_registry
from kairos.bricks.rerank import rerank_registry
from kairos.bricks.intent import intent_registry
from kairos.bricks.intent.embedding_plugin import EmbeddingIntent
from kairos.bricks.intent.llm_plugin import LLMIntent
from kairos.bricks.ingest.engine import IngestEngine
from kairos.bricks.chat.engine import ChatEngine
from kairos.bricks.guardrails.engine import GuardrailsEngine
from kairos.bricks.guardrails.rate_limiter import RateLimiter
from kairos.memory import Memory
from kairos.tracing import Tracer

with open("config.yaml") as f:
    CONFIG = yaml.safe_load(f)["bricks"]

llm = llm_registry.create(CONFIG["kairos-llm"]["impl"], **CONFIG["kairos-llm"]["params"])
llm_guard = llm_registry.create(CONFIG["kairos-llmguard"]["impl"], **CONFIG["kairos-llmguard"]["params"])
embed = embed_registry.create(CONFIG["kairos-embed"]["impl"], **CONFIG["kairos-embed"]["params"])
retrieve = retrieve_registry.create(CONFIG["kairos-retrieve"]["impl"], **CONFIG["kairos-retrieve"]["params"])
rerank_cfg = CONFIG.get("kairos-rerank")
reranker = rerank_registry.create(rerank_cfg["impl"], **rerank_cfg["params"]) if rerank_cfg else None
guardrails = GuardrailsEngine(**CONFIG["kairos-guardrails"], llm_brick=llm_guard,
                               system_prompt_snippet=CONFIG["kairos-chat"]["system_prompt"])
rate_limiter = RateLimiter(**CONFIG.get("kairos-ratelimit", {}))
memory = Memory(window=CONFIG["kairos-chat"]["history_window"], llm_brick=llm)
tracer = Tracer(**CONFIG.get("kairos-tracing", {"enabled": True}))

intent = None
intent_cfg = CONFIG.get("kairos-intent")
if intent_cfg:
    impl = intent_cfg["impl"]
    params = dict(intent_cfg["params"])
    if impl == "keyword":
        intent = intent_registry.create("keyword", **params)
    elif impl == "embedding":
        intent = EmbeddingIntent(embed_brick=embed, **params)
    elif impl == "llm":
        intent = LLMIntent(llm_brick=llm, **params)

chat_engine = ChatEngine(
    llm=llm, embed=embed, retrieve=retrieve, memory=memory, guardrails=guardrails, intent=intent, tracer=tracer,
    reranker=reranker,
    system_prompt=CONFIG["kairos-chat"]["system_prompt"],
    top_k=CONFIG["kairos-chat"]["top_k"],
    retrieve_k=CONFIG["kairos-chat"].get("retrieve_k"),
    history_window=CONFIG["kairos-chat"]["history_window"],
)

ingest_engine = IngestEngine(
    embed, retrieve, llm_brick=llm,
    chunk_size=CONFIG["kairos-ingest"]["chunk_size"],
    chunk_overlap=CONFIG["kairos-ingest"]["chunk_overlap"],
)

app = Flask(__name__, static_folder=".")


@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    return resp


@app.route("/")
def index():
    return send_from_directory(".", "demo_chat.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    client_key = request.remote_addr
    for kind in ("message", "request"):
        allowed, retry_after = rate_limiter.check(client_key, kind)
        if not allowed:
            return jsonify({"ok": False, "error": f"Rate limit exceeded ({kind}). Try again in {retry_after}s."}), 429

    data = request.get_json()
    conv_id = data.get("conversation_id", "default")
    message = data.get("message")
    source = data.get("source") or None
    try:
        result = chat_engine.turn(conv_id, message, source=source)
        return jsonify({"ok": True, **result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/sources", methods=["GET"])
def api_sources():
    try:
        return jsonify({"ok": True, "sources": retrieve.list_sources()})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    client_key = request.remote_addr
    for kind in ("upload", "request"):
        allowed, retry_after = rate_limiter.check(client_key, kind)
        if not allowed:
            return jsonify({"ok": False, "error": f"Rate limit exceeded ({kind}). Try again in {retry_after}s."}), 429

    f = request.files.get("file")
    name = request.form.get("name") or None
    if not f:
        return jsonify({"ok": False, "error": "No file uploaded"}), 400
    path = os.path.join(".", "uploaded_" + f.filename)
    f.save(path)
    try:
        result = ingest_engine.run([path], source=name)
        return jsonify({"ok": True, **result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
