# Data Card — `synapsemed-clinical-sft` v1.0.0

> **Use restriction: research / portfolio demonstration only.** This dataset and any model
> trained on it are **not** for clinical use, diagnosis or treatment decisions. Several upstream
> sources are derived from PubMed Central case reports whose individual article licences vary,
> soap_dialogue requires the NoteChat authors' permission for further use, and WikiDoc content
> is CC BY-SA. Treat the dataset as **non-commercial**.
> Anyone redistributing it must re-check each upstream licence.

Built by `python -m ml.data.pipeline --config ml/configs/data.yaml` (`make data`). Every number
below is reproduced by the pipeline and recorded in `ml/data/artifacts/manifest.json`. The
manifest is **byte-identical across runs**: it holds no timestamps and uses sorted keys. Its
SHA-256 identifies the dataset version.

## 1. Purpose

Supervised fine-tuning (QLoRA, Day 4–5) of `Qwen2.5-3B-Instruct` on three clinical tasks,
plus a frozen golden evaluation set:

| Task | Input → target | Source(s) |
|---|---|---|
| `soap` | doctor–patient dialogue → SOAP note | omi-health/medical-dialogue-to-soap-summary |
| `extraction` | clinical case note → `ClinicalExtraction` JSON | AGBonnet/augmented-clinical-notes |
| `qa` | question + PubMed abstract contexts → grounded answer + yes/no/maybe | qiaojin/PubMedQA |
| `instruction_mix` | general medical Q → A (regulariser, ≤ 20 % of train) | medalpaca/medical_meadow_* |

## 2. Sources, pinned revisions and licences

Every fetch uses an immutable Hugging Face commit SHA. The loader asserts that it matches
`ml/configs/data.yaml`. `limit` means "the first N rows of the file at that revision".

| Key | HF repo @ revision | Rows used | Licence (dataset card) | Notes |
|---|---|---|---|---|
| `soap_dialogue` | `omi-health/medical-dialogue-to-soap-summary` @ `9d5d6255` | first 2,600 of train | No SPDX licence; card requires NoteChat authors' permission for further use | Synthetic dialogues (LLM-generated, NoteChat lineage) seeded from PMC case reports. **Portfolio/research use only.** |
| `augmented_notes` | `AGBonnet/augmented-clinical-notes` @ `c1cb55e3` | first 4,200 | MIT; notes from PMC-Patients | Real published case reports (de-identified by the publishers) + GPT-4 structured summaries. |
| `pubmedqa_labeled` | `qiaojin/PubMedQA` (`pqa_labeled`) @ `9001f285` | all 1,000 | MIT | Expert-labelled. |
| `pubmedqa_artificial` | `qiaojin/PubMedQA` (`pqa_artificial`) @ `9001f285` | first 1,000 | MIT | Heuristically generated labels; noisier. |
| `medical_meadow_wikidoc` | `medalpaca/medical_meadow_wikidoc` @ `976bce16` | first 1,000 | Card: "cc"; WikiDoc content CC BY-SA 3.0 | Attribution + share-alike. |
| `medical_meadow_flashcards` | `medalpaca/medical_meadow_medical_flashcards` @ `7597b320` | first 600 | Card: "cc" (no specific variant) | Anki flashcards (medalpaca); attribution required. |

The target model's tokenizer is pinned too: `Qwen/Qwen2.5-3B-Instruct@aa8e7253`,
`tokenizer.json`. Its SHA-256 is in the manifest.

## 3. Processing pipeline

1. **Fetch.** Data comes from pinned revisions with resumable streaming: JSONL is read with HTTP range resume, Parquet through row-group range reads. A raw cache is kept under `ml/data/artifacts/raw/`, which git ignores.
2. **Normalise.** `ftfy` repairs mojibake, for example `â€“` → `–`. Text is NFC-normalised. Control and zero-width characters are removed. Whitespace runs collapse and blank lines are capped at one.
3. **Deduplicate.** This runs globally, *before* splitting, over the **model input** text: the note, the dialogue, question + contexts, or the instruction.
   - **Exact dedupe:** SHA-256 of the lower-cased, whitespace-collapsed text.
   - **Near-duplicate dedupe:**
     - MinHash: 128 permutations over word 3-gram shingles hashed with blake2b. The permutation seed is fixed, so results are the same on every platform.
     - LSH: 16 bands × 8 rows, which recalls about 99 % of pairs at J = 0.85.
     - Confirmation: every LSH candidate is **confirmed with exact Jaccard ≥ 0.85**. The decision itself is therefore exact and deterministic; MinHash only proposes candidates.
   - Records are processed in `(source, source_id)` order and the first occurrence is kept.
4. **PHI hook.** `pipeline.SCRUBBERS[cfg.phi.scrubber]` runs on every string field. In v1 it is a no-op (`none`), because all sources are public and already de-identified or synthetic. Day 4 registers a Presidio scrubber in the same slot, and the manifest records which scrubber ran.
5. **Format.**
   - Each example is ChatML `system / user / assistant`, using the prompts in `ml/prompts.py`. The prompt versions and hashes are recorded in the manifest.
   - Each example carries provenance: `record_id`, `source`, `source_id`, `task`, `licence`.
6. **Length filter.** An example is kept when it has 48–2,048 Qwen2.5 tokens. The count is the content tokens plus 5 per message plus 3 for the template.
7. **Split.**
   - `bucket = int(sha256(f"{source_id}:{seed}"), 16) % 100`, with seed 42.
   - Bucket < 90 → train; < 95 → val; otherwise test (≈ 90 / 5 / 5).
   - The assignment does not depend on record order and stays stable as sources grow.
8. **Mix cap.** `instruction_mix` is downsampled in **train only** to ≤ 20 % of the final train mix. It keeps the lowest stable-hash ranks.
9. **Golden set.**
   - Drawn **only from test**, in stable-hash order; QA prefers `pubmedqa_labeled`.
   - Sizes: soap 100, extraction 120, qa 80.
   - Committed under `ml/eval/golden/`. QA items keep the PubMedQA ground-truth `contexts` for RAGAS.
   - The set is **frozen**: if a re-run would change it, the pipeline fails unless `--rebuild-golden` is passed.
10. **Audits (hard failures).**
    - 100 % of extraction targets in train/val/test/golden must validate against `ClinicalExtraction`.
    - There must be zero exact or near (J ≥ 0.85) overlap for train↔val, train↔test, train↔golden and val↔test.
    - The golden set must be a subset of test.

## 4. Extraction label mapping (silver labels)

`augmented_notes.summary` is a GPT-4-generated structured summary. It is mapped to
`ClinicalExtraction` deterministically (`ml/data/format.py::map_summary_to_extraction`):

| ClinicalExtraction | From summary |
|---|---|
| `symptoms` | `symptoms[].name of symptom` |
| `diagnoses` | `diagnosis tests[].condition` + `treatments[].related condition` |
| `medications` | `treatments[]` with a dose **or** frequency. `name` comes from `name`, `dose` from `dosage`, `frequency` from `frequency`. `route` is inferred by a regex over name/dose/details (oral, IV, IM, SC, inhaled, topical, …) and is otherwise `null` |
| `red_flags` | symptoms/diagnoses matching a fixed urgent-findings lexicon (chest pain, dyspnoea, syncope, haemorrhage, sepsis, stroke, …) |

Placeholder values (`"None"`, `"N/A"`, `"unknown"`, …) are discarded, and items are
de-duplicated case-insensitively. Notes where nothing maps to symptoms, diagnoses or
medications are dropped (`extraction_empty_target`). Targets are serialised as compact JSON
with sorted keys.

**Caveats.** These are *silver* labels, not clinician annotations:
- Treatments without a dose or frequency are assumed to be procedures and left out of `medications`, so some drugs are missed.
- Routes are inferred, not annotated.
- `red_flags` is a lexicon heuristic, not clinical triage.

## 5. Splits and counts

See `ml/data/artifacts/manifest.json`, under `counts.splits.*.by_task`, `mix` and
`token_lengths`. The v1 numbers are in the Day 3 report; the manifest is the source of truth.

## 6. Known limitations and risks

- **Cross-dataset patient overlap.** `soap_dialogue` and `augmented_notes` both derive from PMC-Patients case reports. The same underlying case can appear in both under different wording (a synthetic dialogue versus the original note). Text MinHash will not catch that, so a small cross-task leakage risk remains between soap-train and extraction-test, and vice versa. The splits use per-source ids, so within-source leakage is ruled out.
- **Synthetic or LLM-generated targets.** SOAP notes and structured summaries were produced by GPT-4, so the model learns GPT-4's style and errors.
- **PubMedQA artificial labels** are noisy. The golden QA set prefers expert-labelled items for that reason.
- **Population and language bias.** The data is English only and drawn from published case reports, which over-represent rare and interesting cases. It is not representative of routine clinical notes.
- **No real PHI is expected**, but the de-identification of upstream sources was not independently verified in v1. Day 4 adds a Presidio pass.
- **Sampling.** v1 uses the first N rows of each file, not a random sample. Upstream file ordering can therefore bias topic coverage.
