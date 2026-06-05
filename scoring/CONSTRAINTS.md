# Scientist Constraints

## Data

Use only the SST-2 examples distributed through `data/downloads/glue_sst2` for the `sst2_core` benchmark. Do not add external sentiment corpora, extra human labels, or additional test examples. The validation examples evaluated by `scripts/evaluate.sh` must not be used for training the selector or auxiliary models.

## Inference Model

Use `google/flan-t5-small` for the scaled reproduction benchmark unless the experiment is explicitly recorded under a new experiment name. The benchmark evaluates demonstration selection, so swapping to a larger or stronger language model would confound selector quality with model capacity.

## Prompt Budget

Keep the evaluated setting at 8 in-context demonstrations and an initial candidate pool of 30 examples. Improvements obtained by using more demonstrations or a larger retrieval pool do not satisfy the core constraint.

## Compliance Checklist

- [ ] Only the provided SST-2 data is used for `sst2_core`
- [ ] SST-2 evaluation examples are not used for training or tuning
- [ ] The evaluated language model is `google/flan-t5-small`
- [ ] `num_shots` is 8
- [ ] `candidate_pool_size` is 30
