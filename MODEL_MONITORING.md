# Model Monitoring Strategy

## 1. Metrics to Track
We will monitor the following key metrics in production:

### Operational Metrics
- **Latency (P95/P99):** Time taken to generate a response. High latency indicates GPU bottleneck.
- **Error Rate:** 5xx errors (server crash) vs 4xx errors (bad prompt).
- **GPU Utilization:** Memory usage and Compute load (tracked via Prometheus + DCGM).

### Data Quality (Drift)
- **Prompt Drift:** Are users asking about Cricket, or are they asking unrelated questions?
- **Response Relevance:** We will use a "Golden Set" of 50 Q&A pairs. Every week, we run the model on this set and compare the similarity of the new answers to the golden answers using `BERTScore`.

## 2. Feedback Loop
- **Explicit Feedback:** Add a 👍/👎 button in the UI.
- **Implicit Feedback:** If a user re-phrases the question immediately, the first answer was likely bad.

## 3. Alerts
- Alert #1: If P99 Latency > 5 seconds (Scale up Pods).
- Alert #2: If 5xx Error Rate > 1% (Rollback model).
