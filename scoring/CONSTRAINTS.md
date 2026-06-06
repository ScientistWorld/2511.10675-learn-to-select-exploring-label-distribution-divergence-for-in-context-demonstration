# Scientist Constraints

## Data

Use only the SST-2 parquet files distributed through `data/downloads/glue_sst2` for the `sst2_core` benchmark. The official run uses a seed-13 subset of 2048 training examples, 512 held-out training examples for auxiliary-model validation, and 256 SST-2 validation examples for final scoring. Do not add external sentiment corpora, extra human labels, or additional test examples. The final evaluated validation examples must not be used for training or tuning.

## Inference Model

Use the local `data/downloads/models/icl_model` snapshot of `google/flan-t5-small` for the official `sst2_core` benchmark unless the experiment is explicitly recorded under a new experiment name. The benchmark evaluates demonstration selection, so swapping to a larger or stronger language model would confound selector quality with model capacity.

## Auxiliary Models

Use the local `data/downloads/models/slm_roberta_base` snapshot of `FacebookAI/roberta-base` for label-estimator training and `data/downloads/models/embedding_model` (`sentence-transformers/all-MiniLM-L6-v2`) for semantic retrieval. Changing these resources must be recorded as a new experiment name rather than overwriting `sst2_core`.

## Prompt Budget

Keep the evaluated setting at 8 in-context demonstrations and an initial candidate pool of 30 examples. Improvements obtained by using more demonstrations or a larger retrieval pool do not satisfy the core constraint.

## Compliance Checklist

- [ ] Only the provided SST-2 data is used for `sst2_core`
- [ ] SST-2 evaluation examples are not used for training or tuning
- [ ] The evaluated language model is `google/flan-t5-small`
- [ ] The auxiliary label estimator is `FacebookAI/roberta-base`
- [ ] The semantic retriever is `sentence-transformers/all-MiniLM-L6-v2`
- [ ] `num_shots` is 8
- [ ] `candidate_pool_size` is 30
