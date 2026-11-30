# System Evaluation Dashboard

The Streamlit application includes an **ارزیابی سیستم** tab. It records Q&A requests in `processed/evaluation.db` and reports the following system-level metrics.

## Answer quality (human evaluation)

After a Q&A answer appears, rate it from 1 (poor) to 5 (excellent). The dashboard reports the average of submitted ratings. These ratings remain separate from the automatic model-based judge.

## Automatic evidence judge

When enabled, a second call to the selected local or cloud model evaluates the generated answer against the retrieved review excerpts supplied to the answer generator. It returns an overall score (1–5), groundedness percentage, relevance and completeness scores, supported and unsupported claims, and a short explanation. Results are stored with each query and summarized in the dashboard.

The judge is an automated estimate and can itself be wrong. It is useful for flagging unsupported statements, but human review should remain the final quality check. The judge does not replace the human rating or the manually entered Grounded Claim Ratio.

## Grounding (Grounded Claim Ratio)

For each answer, count the verifiable claims and the claims directly supported by retrieved evidence:

`Grounded Claim Ratio = grounded claims / total verifiable claims`

The dashboard aggregates counts across evaluated answers. If no claim counts have been entered, the ratio is shown as unavailable.

## Cost and token usage

The application records input and output token counts when the model provider returns usage metadata. Enter the provider's USD prices per one million input/output tokens in the sidebar. These rates apply to new queries, and the cost is recorded per query.

For local Ollama inference, API cost is recorded as zero; hardware and electricity costs are excluded. If a provider does not return token usage, token counts and API cost remain unavailable rather than being estimated.

## Failure analysis

Runtime errors and answers with no retrieved evidence are logged as failed queries. In the evaluation tab, select a failed query and enter its root cause and proposed improvement. This makes the failure log useful for documenting recurring retrieval, model-availability, and configuration issues.

## Latency

End-to-end Q&A latency is measured in milliseconds. The dashboard reports the arithmetic mean and P95 (nearest-rank percentile) over logged requests.

## Storage

Evaluation data is stored separately from the product database in `processed/evaluation.db`. The evaluation tab provides a control to clear this history.
