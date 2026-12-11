
# ============================================================
# RAG Self Improving
# Self-Healing Multi-Agent RAG System
# Google ADK + DeepSeek + FAISS + Gradio
# ============================================================

# INSTALL FIRST IN COLAB:
# !pip install -q google-adk litellm sentence-transformers faiss-cpu rank-bm25 gradio nest_asyncio pandas

import os
import re
import json
import math
import time
import uuid
import asyncio
import nest_asyncio
import numpy as np
import gradio as gr

from google.colab import userdata

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import faiss

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

nest_asyncio.apply()

# ============================================================
# 1. CONFIGURATION
# ============================================================

DEEPSEEK_API_KEY = userdata.get("DEEPSEEK_API_KEY")

if not DEEPSEEK_API_KEY:
    raise ValueError("Add DEEPSEEK_API_KEY in Colab Secrets.")

os.environ["DEEPSEEK_API_KEY"] = DEEPSEEK_API_KEY

MODEL_ID = "deepseek/deepseek-chat"

print("Loading embedding models...")

embedder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# ============================================================
# 2. KNOWLEDGE BASE
# ============================================================

DOCUMENTS = [
    {
        "id": "HR-001",
        "title": "Remote Work Leave Policy 2025",
        "version": "2025",
        "status": "current",
        "text": """
        Remote employees receive 20 days of annual paid leave.
        Submit requests through the HR portal at least
        3 working days in advance. Managers approve requests.
        """
    },
    {
        "id": "HR-002",
        "title": "Remote Work Leave Policy 2023",
        "version": "2023",
        "status": "superseded",
        "text": """
        Remote employees receive 15 days of annual paid leave.
        Requests should be emailed to the manager 7 days
        in advance. This policy has been replaced.
        """
    },
    {
        "id": "HR-003",
        "title": "Hybrid Work Guidelines",
        "version": "2025",
        "status": "current",
        "text": """
        Hybrid employees should work from office at least
        2 days every week. Remote exceptions require
        manager approval.
        """
    },
    {
        "id": "HR-004",
        "title": "Sick Leave Policy",
        "version": "2025",
        "status": "current",
        "text": """
        Full-time employees receive 10 sick leave days
        per calendar year. A medical certificate may be
        requested for absences longer than 2 working days.
        """
    },
    {
        "id": "IT-001",
        "title": "Password and MFA Standard",
        "version": "2025",
        "status": "current",
        "text": """
        Employees must use multi-factor authentication.
        Passwords must contain at least 14 characters.
        Suspected account compromise must be reported
        to Security immediately.
        """
    },
    {
        "id": "SEC-001",
        "title": "Security Incident Reporting",
        "version": "2025",
        "status": "current",
        "text": """
        Report suspected phishing, data exposure, or
        account compromise to Security Operations using
        the incident portal. Preserve relevant timestamps.
        """
    },
    {
        "id": "FIN-001",
        "title": "Travel Reimbursement Policy",
        "version": "2025",
        "status": "current",
        "text": """
        Domestic travel expenses must be submitted within
        30 calendar days after travel. Receipts are required
        for expenses above INR 500.
        """
    },
    {
        "id": "OPS-001",
        "title": "Customer Support Escalation",
        "version": "2025",
        "status": "current",
        "text": """
        Critical customer incidents must be acknowledged
        within 15 minutes and escalated to the on-call
        operations lead.
        """
    }
]

QA_SET = [
    {
        "question": "How many annual paid leave days do remote employees receive under the current policy?",
        "relevant": ["HR-001"]
    },
    {
        "question": "What is the sick leave entitlement?",
        "relevant": ["HR-004"]
    },
    {
        "question": "What must employees do after account compromise?",
        "relevant": ["IT-001", "SEC-001"]
    },
    {
        "question": "What is the travel reimbursement deadline?",
        "relevant": ["FIN-001"]
    }
]

# ============================================================
# 3. CHUNKING ENGINE
# ============================================================

def create_chunks(documents, size=55, overlap=10):

    chunks = []

    for doc in documents:

        words = doc["text"].split()

        step = max(1, size - overlap)

        for i in range(0, len(words), step):

            chunk = " ".join(words[i:i + size])

            if not chunk:
                continue

            chunks.append({
                "chunk_id": f'{doc["id"]}-{i}',
                "doc_id": doc["id"],
                "title": doc["title"],
                "version": doc["version"],
                "status": doc["status"],
                "text": chunk
            })

    return chunks


# ============================================================
# 4. RETRIEVAL ENGINE
# ============================================================

class RetrievalEngine:

    def __init__(self, documents, size=55, overlap=10):

        self.documents = documents
        self.size = size
        self.overlap = overlap

        self.build_index()

    def build_index(self):

        self.chunks = create_chunks(
            self.documents,
            self.size,
            self.overlap
        )

        texts = [x["text"] for x in self.chunks]

        embeddings = embedder.encode(
            texts,
            normalize_embeddings=True
        ).astype("float32")

        self.index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        self.index.add(embeddings)

        self.bm25 = BM25Okapi([
            re.findall(r"\w+", x.lower())
            for x in texts
        ])

    def retrieve(
        self,
        query,
        mode="hybrid",
        top_k=5,
        use_reranker=False,
        include_old=True
    ):

        q_embedding = embedder.encode(
            [query],
            normalize_embeddings=True
        ).astype("float32")

        dense_scores, dense_ids = self.index.search(
            q_embedding,
            min(len(self.chunks), top_k * 4)
        )

        dense = {
            int(i): float(s)
            for i, s in zip(dense_ids[0], dense_scores[0])
            if i >= 0
        }

        tokens = re.findall(r"\w+", query.lower())

        bm_scores = np.asarray(
            self.bm25.get_scores(tokens)
        )

        bm_ids = np.argsort(bm_scores)[::-1][
            :min(len(self.chunks), top_k * 4)
        ]

        bm = {
            int(i): float(bm_scores[i])
            for i in bm_ids
        }

        if mode == "dense":

            scores = dense
            candidates = list(dense)

        elif mode == "bm25":

            scores = bm
            candidates = list(bm)

        else:

            candidates = list(
                dict.fromkeys(list(dense) + list(bm))
            )

            dr = {
                idx: rank + 1
                for rank, idx in enumerate(dense)
            }

            br = {
                idx: rank + 1
                for rank, idx in enumerate(bm)
            }

            scores = {
                idx:
                1 / (60 + dr.get(idx, 9999))
                + 1 / (60 + br.get(idx, 9999))
                for idx in candidates
            }

        results = []

        for idx in candidates:

            row = dict(self.chunks[idx])

            row["score"] = scores[idx]

            if include_old or row["status"] == "current":

                results.append(row)

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        if use_reranker and results:

            pairs = [
                (query, x["text"])
                for x in results[:20]
            ]

            scores = reranker.predict(pairs)

            for row, score in zip(results, scores):

                row["rerank_score"] = float(score)

            results.sort(
                key=lambda x: x["rerank_score"],
                reverse=True
            )

        return results[:top_k]


engine = RetrievalEngine(DOCUMENTS)

# ============================================================
# 5. RETRIEVAL EVALUATION
# ============================================================

def evaluate(results, relevant, k=5):

    retrieved = [
        x["doc_id"]
        for x in results[:k]
    ]

    relevant = set(relevant)

    hits = [
        int(x in relevant)
        for x in retrieved
    ]

    precision = sum(hits) / k

    recall = (
        len(set(retrieved) & relevant)
        / max(1, len(relevant))
    )

    mrr = next(
        (1 / (i + 1) for i, h in enumerate(hits) if h),
        0
    )

    dcg = sum(
        h / math.log2(i + 2)
        for i, h in enumerate(hits)
    )

    idcg = sum(
        1 / math.log2(i + 2)
        for i in range(min(len(relevant), k))
    )

    ndcg = dcg / idcg if idcg else 0

    return {
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "MRR": round(mrr, 3),
        "NDCG": round(ndcg, 3)
    }


# ============================================================
# 6. GOOGLE ADK MULTI-AGENT SYSTEM
# ============================================================

AGENT_INSTRUCTIONS = {

    "retrieval_diagnostic":
    """
    You are a Retrieval Diagnostic Agent.

    Investigate:
    - Low retrieval recall
    - Stale documents
    - Incorrect ranking
    - Missing evidence
    - Keyword mismatch

    Return JSON:
    diagnosis, evidence, recommended_actions, confidence.
    """,

    "query_rewriter":
    """
    You are a Query Rewriting Agent.

    Generate 3 alternative search queries.
    Preserve original intent and important entities.

    Return JSON:
    rewritten_queries.
    """,

    "chunk_optimizer":
    """
    You are a Chunking Optimization Agent.

    Recommend chunk size from:
    35, 55, 80

    Recommend overlap from:
    5, 10, 15

    Return JSON:
    chunk_size, overlap, reason.
    """,

    "reranking_agent":
    """
    You are a Reranking Agent.

    Determine whether cross encoder reranking
    should be enabled.

    Return JSON:
    use_reranking, reason.
    """,

    "evaluation_agent":
    """
    You are an Evaluation Agent.

    Compare initial and recovered metrics.

    Determine whether recovery improved
    retrieval quality.

    Return JSON:
    accepted, explanation, risks.
    """,

    "recovery_orchestrator":
    """
    You are the Recovery Orchestrator.

    Select recovery actions from:

    query_rewrite
    hybrid_search
    rerank
    rebuild_chunks
    exclude_superseded

    Return JSON:
    actions, rationale.
    """
}


AGENTS = {

    name: LlmAgent(
        name=name,
        model=LiteLlm(model=MODEL_ID),
        instruction=instruction,
        generate_content_config=types.GenerateContentConfig(
            temperature=0.1
        )
    )

    for name, instruction in AGENT_INSTRUCTIONS.items()
}


# ============================================================
# 7. ADK AGENT EXECUTION
# ============================================================

def run_agent(agent_name, prompt):

    agent = AGENTS[agent_name]

    session_service = InMemorySessionService()

    app_name = "rag_doctor"
    user_id = "colab_user"
    session_id = str(uuid.uuid4())

    async def execute():

        await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id
        )

        runner = Runner(
            agent=agent,
            app_name=app_name,
            session_service=session_service
        )

        message = types.Content(
            role="user",
            parts=[types.Part(text=prompt)]
        )

        response = ""

        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=message
        ):

            if event.is_final_response():

                if event.content and event.content.parts:

                    response = "\n".join(
                        p.text
                        for p in event.content.parts
                        if getattr(p, "text", None)
                    )

        return response

    return asyncio.get_event_loop().run_until_complete(
        execute()
    )


def parse_json(response):

    match = re.search(
        r"\{.*\}",
        response,
        re.DOTALL
    )

    if not match:
        return {}

    try:
        return json.loads(match.group())

    except Exception:
        return {}


# ============================================================
# 8. SELF-HEALING ORCHESTRATION
# ============================================================

def self_heal(query, failure_mode="normal"):

    logs = []

    # Initial retrieval

    if failure_mode == "poor_chunks":

        local_engine = RetrievalEngine(
            DOCUMENTS,
            size=18,
            overlap=2
        )

        initial = local_engine.retrieve(
            query, "dense", 5
        )

    else:

        local_engine = engine

        initial = engine.retrieve(
            query,
            mode="dense" if failure_mode in [
                "stale", "keyword_mismatch"
            ] else "hybrid",
            top_k=5,
            use_reranker=False,
            include_old=failure_mode != "normal"
        )

    logs.append("Initial retrieval completed.")

    # Diagnostic Agent

    diagnosis = parse_json(
        run_agent(
            "retrieval_diagnostic",
            json.dumps({
                "query": query,
                "failure_mode": failure_mode,
                "results": initial
            }, default=str)
        )
    )

    logs.append(
        "Retrieval Diagnostic Agent completed."
    )

    # Recovery Orchestrator

    plan = parse_json(
        run_agent(
            "recovery_orchestrator",
            json.dumps({
                "query": query,
                "diagnosis": diagnosis,
                "available_actions": [
                    "query_rewrite",
                    "hybrid_search",
                    "rerank",
                    "rebuild_chunks",
                    "exclude_superseded"
                ]
            })
        )
    )

    allowed = {
        "query_rewrite",
        "hybrid_search",
        "rerank",
        "rebuild_chunks",
        "exclude_superseded"
    }

    actions = [
        a for a in plan.get("actions", [])
        if a in allowed
    ][:4]

    # Enforce an appropriate recovery action for reproducible demos.

    forced = {
        "stale": "exclude_superseded",
        "keyword_mismatch": "query_rewrite",
        "poor_ranking": "rerank",
        "poor_chunks": "rebuild_chunks"
    }.get(failure_mode)

    if forced and forced not in actions:
        actions.append(forced)

    logs.append(
        f"Orchestrator selected: {actions}"
    )

    # Query rewriting

    queries = [query]

    if "query_rewrite" in actions:

        rewritten = parse_json(
            run_agent(
                "query_rewriter",
                json.dumps({"query": query})
            )
        )

        alternatives = rewritten.get(
            "rewritten_queries", []
        )

        if isinstance(alternatives, list):

            queries += [
                str(x) for x in alternatives[:3]
            ]

        logs.append(
            "Query Rewriting Agent completed."
        )

    # Chunk optimization

    if "rebuild_chunks" in actions:

        chunk_plan = parse_json(
            run_agent(
                "chunk_optimizer",
                json.dumps({
                    "query": query,
                    "current_chunk_size": local_engine.size
                })
            )
        )

        size = int(chunk_plan.get("chunk_size", 55))
        overlap = int(chunk_plan.get("overlap", 10))

        size = min(80, max(35, size))
        overlap = min(15, max(5, overlap))

        local_engine = RetrievalEngine(
            DOCUMENTS,
            size=size,
            overlap=overlap
        )

        logs.append(
            f"Chunking Agent rebuilt index: {size}/{overlap}"
        )

    # Reranking decision

    use_reranker = "rerank" in actions

    if use_reranker:

        decision = parse_json(
            run_agent(
                "reranking_agent",
                json.dumps({
                    "query": query,
                    "candidates": initial[:5]
                }, default=str)
            )
        )

        use_reranker = decision.get(
            "use_reranking", True
        )

        logs.append(
            "Reranking Agent completed."
        )

    # Recovery retrieval

    mode = (
        "hybrid"
        if "hybrid_search" in actions
        or "query_rewrite" in actions
        else "dense"
    )

    include_old = (
        "exclude_superseded" not in actions
    )

    recovered_pool = []

    for q in queries:

        recovered_pool.extend(
            local_engine.retrieve(
                q,
                mode=mode,
                top_k=10,
                use_reranker=use_reranker,
                include_old=include_old
            )
        )

    unique = {}

    for row in recovered_pool:

        key = row["chunk_id"]

        score = row.get(
            "rerank_score", row["score"]
        )

        previous = unique.get(key)

        if previous is None or score > previous.get(
            "rerank_score", previous["score"]
        ):
            unique[key] = row

    recovered = sorted(
        unique.values(),
        key=lambda x: x.get(
            "rerank_score", x["score"]
        ),
        reverse=True
    )[:5]

    # Evaluation

    qa = next(
        (
            x for x in QA_SET
            if x["question"].lower() == query.lower()
        ),
        None
    )

    before = (
        evaluate(initial, qa["relevant"])
        if qa else None
    )

    after = (
        evaluate(recovered, qa["relevant"])
        if qa else None
    )

    evaluation = parse_json(
        run_agent(
            "evaluation_agent",
            json.dumps({
                "baseline_metrics": before,
                "recovered_metrics": after
            })
        )
    )

    logs.append(
        "Evaluation Agent completed."
    )

    accepted = bool(
        evaluation.get("accepted", False)
    )

    # Deterministic benchmark guardrail

    if before and after:

        safe = (
            after["NDCG"] >= before["NDCG"] - 0.05
            and after["Precision"] >= before["Precision"] - 0.20
        )

        improved = any(
            after[m] > before[m]
            for m in ["Recall", "MRR", "NDCG"]
        )

        accepted = safe and improved

    return {
        "initial": initial,
        "recovered": recovered,
        "diagnosis": diagnosis,
        "plan": plan,
        "before": before,
        "after": after,
        "evaluation": evaluation,
        "accepted": accepted,
        "logs": logs
    }


# ============================================================
# 9. GROUNDED ANSWER GENERATION
# ============================================================

def generate_answer(query, results):

    if not results:

        return (
            "Insufficient evidence in the knowledge base. "
            "I cannot provide a reliable answer."
        )

    context = "\n\n".join(
        f"""
        [SOURCE {x['doc_id']}]
        {x['title']}
        Status: {x['status']}
        {x['text']}
        """
        for x in results
    )

    answer_agent = LlmAgent(
        name="grounded_answer_agent",
        model=LiteLlm(model=MODEL_ID),
        instruction="""
        Answer using ONLY supplied evidence.

        Cite factual statements with [SOURCE DOC_ID].

        Prefer current documents.

        If evidence is insufficient, abstain.
        """
    )

    response = run_agent(
        "grounded_answer_agent",
        f"QUESTION: {query}\n\nEVIDENCE:\n{context}"
    )

    valid_ids = {
        x["doc_id"] for x in results
    }

    cited = set(
        re.findall(
            r"\[SOURCE\s+([A-Z]+-\d+)\]",
            response
        )
    )

    if cited - valid_ids:

        response += (
            "\n\nWARNING: Unknown citation IDs detected: "
            + str(cited - valid_ids)
        )

    return response


# ============================================================
# 10. GRADIO INTERACTIVE DASHBOARD
# ============================================================

def test_system(query, failure_mode):

    if not query.strip():

        return (
            "Enter a question.",
            "",
            "",
            "",
            ""
        )

    start = time.time()

    result = self_heal(
        query,
        failure_mode
    )

    answer = generate_answer(
        query,
        result["recovered"]
    )

    initial_df = result["before"]
    recovered_df = result["after"]

    metrics_output = json.dumps({
        "initial_metrics": initial_df,
        "recovered_metrics": recovered_df,
        "recovery_accepted": result["accepted"]
    }, indent=2)

    evidence = "\n\n".join(
        f"""
        DOCUMENT: {x['doc_id']}
        TITLE: {x['title']}
        STATUS: {x['status']}
        SCORE: {x['score']}

        {x['text']}
        """
        for x in result["recovered"]
    )

    trace = "\n\n".join(
        result["logs"]
    )

    diagnosis = json.dumps(
        result["diagnosis"],
        indent=2
    )

    plan = json.dumps(
        result["plan"],
        indent=2
    )

    duration = round(
        time.time() - start, 2
    )

    status = (
        f"Recovery accepted: {result['accepted']}\n"
        f"Execution time: {duration} seconds"
    )

    return (
        answer,
        diagnosis,
        plan,
        metrics_output,
        evidence + "\n\n" + trace + "\n\n" + status
    )


with gr.Blocks(
    theme=gr.themes.Soft(),
    title="RAG Doctor"
) as demo:

    gr.Markdown("""
    # 🩺 RAG Doctor
    ### Autonomous Self-Healing Multi-Agent RAG

    Diagnose retrieval failures, coordinate recovery,
    and evaluate the recovered evidence.
    """)

    query = gr.Textbox(
        label="Enter your question",
        placeholder="How many annual leave days do remote employees receive?",
        lines=3
    )

    failure = gr.Dropdown(
        choices=[
            "normal",
            "stale",
            "keyword_mismatch",
            "poor_ranking",
            "poor_chunks"
        ],
        value="normal",
        label="Simulate retrieval condition"
    )

    run = gr.Button(
        "🩺 Run Self-Healing RAG",
        variant="primary"
    )

    with gr.Tab("Final Answer"):

        answer = gr.Markdown()

    with gr.Tab("Retrieval Diagnosis"):

        diagnosis = gr.Code(
            language="json"
        )

    with gr.Tab("Recovery Plan"):

        plan = gr.Code(
            language="json"
        )

    with gr.Tab("Evaluation"):

        metrics_output = gr.Code(
            language="json"
        )

    with gr.Tab("Retrieved Evidence & Agent Trace"):

        evidence = gr.Textbox(
            lines=20
        )

    run.click(
        fn=test_system,
        inputs=[query, failure],
        outputs=[
            answer,
            diagnosis,
            plan,
            metrics_output,
            evidence
        ]
    )


# ============================================================
# 11. LAUNCH
# ============================================================

print("RAG Doctor is ready.")

demo.launch(
    share=True,
    debug=True
)
