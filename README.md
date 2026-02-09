# Cricket Inference Technical Test (SFT / LoRA, IPL Dataset)

**Last updated:** 2025-09-04 13:28 UTC

This is an offline, open-book technical assessment. You may use documentation and public resources, but the work you submit must be your own.

---

## Dataset
You are provided a **curated dataset for one IPL season** in Q&A format.
- Use this dataset only for training and evaluation.
- Allowed fine-tuning methods: **Supervised Fine-Tuning (SFT)** or **LoRA/QLoRA**.

---

## Model Choice & Training Environment
- You may choose either a **small language model (SLM)** or a **larger LLM**, depending on your hardware.  
- **CPU or single GPU is absolutely fine** for this test.  
- If you do have access to a **GPU cluster**, feel free to use it—that’s a bonus, not a requirement.  
- Training runs do not need to be heavy—keep them small and reproducible.  

---

## Objective
Enable a user to ask a **cricket statistics question** about the provided IPL season and have the system answer it.  
We understand the answers won’t always be perfect or 100% accurate or 100% complete — what we care about is your **thinking, approach, and ability to write production-grade code**.

## IPL Sample Data
The IPL sample data is provided in data folder. This data is property of Xansr and can only be used for this test purposes. Any other usage of the data whatsoever will be voilation of the test agreement and subject to prosecution.

---

## Tasks

1. **Fine-Tuning (SFT or LoRA)**  
   - Fine-tune your chosen model on the provided IPL Q&A dataset.  
   - Must run reproducibly on CPU or single GPU.  
   - Push your fine-tuned model to a **private Hugging Face repo**.  

2. **Inference Service (FastAPI)**  
   - Endpoints: `/infer`, `/healthz`, `/readyz`.  
   - Load your model from the **private HF repo** using an access token (`HF_TOKEN` env var).  
   - Provide a `Dockerfile`.

3. **Multi-Agent Orchestration**  
   - Example:  
     - **RetrieverAgent**: computes cricket stats (e.g., runs in last N overs).  
     - **AnalystAgent**: queries fine-tuned model with the stats as context.  
   - Deliverable: `agents/multi_agent.py`.

4. **Deployment (AKS/Helm)**  
   - Helm chart + manifests.  
   - Include GPU resource hints.  
   - Inject `HF_TOKEN` as env var.

5. **Observability & Testing**  
   - Log latency per request.  
   - Provide one integration test for `/infer`.  
   - Document performance considerations.

6. **Model Monitoring (Document)**  
   - In `MODEL_MONITORING.md`, describe how you would monitor accuracy & relevance in production.  
   - Cover: eval set usage, feedback collection, drift detection.  
   - No need to implement.

7. **Accuracy Scaling Strategy (Document)**  
   - In this `README.md`, include a short plan for how you would **increase accuracy if given scaled GPU compute**.  
   - Consider: larger base model, longer context, more/cleaner training data, better LoRA hyperparameters, improved retrieval/tooling, etc.  
   - No need to implement—just outline your approach.

---

## Deliverables
- `scripts/train_sft.py`  
- `service/app.py` + `Dockerfile`  
- `agents/multi_agent.py`  
- `deploy/helm/`  
- `tests/test_inference.py`  
- `MODEL_MONITORING.md`  
- This `README.md` (instructions + your decisions/plan below)

---

## Rubric Benchmarks
You will be benchmarked and evaluated on the following criteria.
- **Fine-Tuning (SFT/LoRA, HF repo publish)** — 45%  
- **Inference Service (FastAPI + HF repo loading)** — 25%  
- **Multi-Agent Orchestration** — 15%  
- **Deployment (AKS/Helm)** — 5%  
- **Observability & Testing** — 5%  
- **Accuracy Scaling Strategy (documented)** — 5%  

---

# Candidate Decisions & Plans

- **Base Model Chosen (SLM or LLM):** Unsloth/Llama-3-8b-Instruct-bnb-4bit
- **SFT vs LoRA (and why):** QLoRA (Quantized LoRA). We chose this because full fine-tuning of an 8B model requires ~80GB GPU memory. QLoRA allows us to train on a single T4 GPU (16GB) by freezing the base model in 4-bit and only training <1% of parameters (adapters).
- **Training Setup (CPU / GPU / Cluster):** Single NVIDIA T4 GPU (Google Colab).
- **HF Private Repo (name):** akshitj/cricket-llama3-adapter (Adapter) / unsloth/llama-3-8b-Instruct-bnb-4bit (Base).
- **Inference Approach (load & cache, batching):** We load the base model and adapter into GPU memory once at startup (`startup_event`). We use FastAPI with Uvicorn workers. We process requests sequentially to avoid OOM on the single GPU, but production would use batching (e.g., vLLM).
- **Multi-Agent Design (retriever/tooling → analyst/model):** We used a Sequential Chain:
  1. **RetrieverAgent:** Scans local JSON files using keyword matching to find raw stats (e.g., "Kohli runs").
  2. **AnalystAgent:** Constructs a prompt with the retrieved context and sends it to the Fine-Tuned LLM to generate a natural language response.
- **Observability Notes (latency logs, metrics):** We log server startup time and request processing status via standard Uvicorn logs. In production, we would export metrics (P99 latency, GPU utilization) to Prometheus and visualize them in Grafana.

## Accuracy Scaling Strategy

- **Model capacity:** Scale up from Llama-3-8B to **Llama-3-70B**. The larger model has significantly better reasoning capabilities for complex cricket queries (e.g., comparing strike rates across seasons).
- **Data & training:**
  1. **Data Quality:** Move from raw JSON dumps to cleaner, structured SQL tables for the Retriever.
  2. **Continued Pre-training (CPT):** Before SFT, train the model on millions of cricket news articles and commentary logs to teach it the "language" of cricket.
  3. **RLHF:** Implement Reinforcement Learning from Human Feedback to align the model to be more factual and less hallucination-prone.
- **Retrieval/tooling:** Replace the simple keyword search with a **Vector Database (RAG)** like Pinecone or Milvus. This allows semantic search (e.g., asking for "best bowler" retrieves stats for "highest wicket-taker" even if the words don't match exactly).
- **Inference-time tricks:**
  1. **Chain-of-Thought (CoT):** Force the model to "think" before answering (e.g., "First I will find the runs, then I will compare them...").
  2. **Self-Consistency:** Generate 5 answers and pick the most common one.
- **Evaluation loop:** Build an automated "LLM-as-a-Judge" pipeline. Use GPT-4 to grade our model's answers against a Gold Set of 100 verified cricket facts every time we retrain.

## Observability & Testing (Details)

- **Latency Logging:** The current `app.py` uses Uvicorn's access logger, which outputs the processing time for every request (e.g., `POST /infer 200 OK 450ms`).
- **Integration Test:** A `pytest` suite is provided in `tests/test_inference.py` which spins up a TestClient, hits the `/infer` endpoint, and asserts a valid HTTP 200 response with a non-empty answer.
- **Performance Considerations:**
  - **Cold Start:** The model takes ~2-3 minutes to load into GPU memory. We verify readiness using the `/readyz` endpoint.
  - **Throughput:** On a single T4 GPU, we expect ~5-10 tokens/sec. For high traffic, we would switch to **vLLM** or **TGI** (Text Generation Inference) which supports continuous batching and PagedAttention for 10x higher throughput.
