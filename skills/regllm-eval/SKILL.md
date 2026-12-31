---
name: regllm-eval
description: Evaluate a supplied predictions file against matching regllm records, explain overall and per-task scores, and identify missing predictions without treating scores as legal correctness.
---

# Evaluate answers

1. Check that `regllm --help` works. If it is missing, suggest
   `uv tool install git+https://github.com/esploro-group/regllm` and stop.
2. Ask for the user's existing predictions file and matching records file or output directory.
   Preserve the record IDs and citations; don't fabricate or fill in answers for missing
   predictions. Keep restricted records and answers inside the firm. Do not make model calls
   or send files anywhere. For model evaluation, use predictions for the held-out eval records.
3. Score locally with the JSON output (replace the paths):

   ```sh
   regllm eval "./predictions.jsonl" --records "./out/records" --json
   ```

   Stop and explain any failure. Don't report an empty or incomplete prediction set as a
   complete evaluation; report the scored and missing counts from the JSON. The missing count
   covers the split(s) represented in the predictions; verify that those are the intended splits.
4. Report the overall score and `by_task` rows with the number of answers scored (`n`).
   Explain the component metrics:
   - `score`: combined deterministic grade for the task.
   - `citation`: whether the expected citations are named.
   - `grounding`: overlap of the reference answer's key words with the predicted answer.
   - `verdict`: agreement with the expected Yes/No answer or explicit label for a
     compliance check. Null means not applicable, not zero.
   These are averages over the scored rows, not a measure of legal accuracy. Check the
   [scope](https://github.com/esploro-group/regllm/blob/main/docs/scope.md) for limitations.
5. Always state that a high score is not legal correctness. Wrong answers can use the right
   words and correct answers may be phrased differently. The user needs compliance and legal
   review; regllm does not certify compliance, give legal advice, train or host models.
