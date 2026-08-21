# Base vs. finetuned: gemma-4-E4B-it on the neuroscribe test set

Same 119 test examples (20 held-out patients), same prompts, same scoring pipeline. Only difference: LoRA adapter loaded (finetuned) vs. `model.disable_adapter()` (base).

## Headline metrics

| Metric | Base model | Finetuned | Delta |
|---|---|---|---|
| Groundedness pass rate | 99.2% | 99.2% | +0.0pp |
| Numeric hallucination rate | 0.0% | 0.0% | +0.0pp |
| ROUGE-L | 0.494 | 0.754 | +0.260 |
| BERTScore F1 | 0.875 | 0.959 | +0.084 |

## By row type

| Type | n | Base grounded | FT grounded | Base ROUGE-L | FT ROUGE-L |
|---|---|---|---|---|---|
| concise_clinical_note | 20 | 100.0% | 100.0% | 0.426 | 0.689 |
| detailed_report | 20 | 100.0% | 100.0% | 0.384 | 0.846 |
| plain_language_summary | 20 | 100.0% | 100.0% | 0.283 | 0.544 |
| qa | 59 | 98.3% | 98.3% | 0.626 | 0.817 |

## Examples where finetuning fixed a base-model groundedness failure

None found — base model didn't fail groundedness on any example the finetuned model passed.
