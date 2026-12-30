# Frozen features for the six benchmarks

Run the commands below from the repository root with Python 3.11 or 3.12.
Install a matching PyTorch and TorchVision pair for your CPU or CUDA runtime,
then run the offline tests. The historical CUDA runs used PyTorch 2.7.1.
The text encoder uses Transformers 4.51.3.

```sh
python -m pip install -r features/requirements.txt
python features/test_extract.py
```

## Local inputs

Obtain the datasets and pretrained weights from their providers under the
applicable terms. The extractor works offline and only needs the files for
the selected task. Keep the original file contents and ordering, including
CSV line endings. The following tree uses `data/raw` and `data/checkpoints`
as examples.

```text
data/raw/
  cifar-100-python/{train,test,meta}
  food-101/{images,meta}
  OfficeHomeDataset_10072016/{Art,Clipart,Product,Real World}/<class>/<image>
  clinc-full.json
  bank-train.csv
  bank-test.csv
  ledgar/{train,validation,test}-00000-of-00001.parquet
data/checkpoints/
  vit_b_16-c867db91.pth
  resnet50-11ad3fa6.pth
  bert/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json,vocab.txt}
```

- Use the Python release of CIFAR-100, the extracted [ETH Food-101 archive](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) and the four original Office-Home domains. Verify the Food-101 archive against the SHA-256 in [reference.json](reference.json) before extracting it.
- Use `data_full.json` from [CLINC OOS evaluation](https://github.com/clinc/oos-eval) as `clinc-full.json`. Only the 150 in-scope intents are encoded. Use PolyAI BANKING77's original `train.csv` and `test.csv` with the `bank-` prefix.
- Use the three [LexGLUE LEDGAR Parquet shards](https://huggingface.co/datasets/coastalcph/lex_glue/tree/c23fdff1a6bf74e0e1a71cb86f1e781d37da888c/ledgar) with their embedded label metadata.
- Use TorchVision's ViT-B/16 ImageNet-1K V1 and ResNet-50 ImageNet-1K V2 state dictionaries and the five files above from [BERT-Base Uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594).

## Build the caches

```sh
build_features() {
  for task in c100-linear food-res office-vit clinc-bert bank-bert ledgar-bert
  do
    python features/extract.py --task "$task" --raw data/raw \
      --checkpoints data/checkpoints --out data/features --split "$1" || return 1
  done
}
build_features train-val
```

After selecting and locking configurations on the validation data, run
`build_features test` in the same shell. To replay already locked settings
from scratch, `build_features all` builds every split in one pass. Existing
splits are never overwritten. Keep the environment and batch size fixed
between passes. The test pass checks the earlier files against their receipt.
The first pass writes no test features. Some distributions package all splits
together, so it still reads the CLINC JSON, indexes Office-Home filenames
and lets TorchVision check the CIFAR files.

The default device is CUDA. Add `--device cpu` for CPU extraction. The default
batch sizes are 512 for CIFAR-100, 128 for the other vision tasks and 192 for
text. Reduce `--batch-size` if necessary. `--workers` sets vision loader workers.

Each file in `data/features/<task>/{train,val,test}.pt` contains a CPU tuple
`(X, y)` with float32 features of shape `[rows, width]` and zero-based int64
labels of shape `[rows]`. A dash indicates that the trainer takes the
validation rows from the training cache.

| Task | Encoder | Width | Classes | Train | Val | Test |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| c100-linear | ViT-B/16 | 768 | 100 | 50,000 | — | 10,000 |
| food-res | ResNet-50 | 2,048 | 101 | 75,750 | — | 25,250 |
| office-vit | ViT-B/16 | 768 | 65 | 9,554 | 3,017 | 3,017 |
| clinc-bert | BERT | 768 | 150 | 15,000 | 3,000 | 4,500 |
| bank-bert | BERT | 768 | 77 | 9,000 | 1,003 | 3,080 |
| ledgar-bert | BERT | 768 | 100 | 60,000 | 10,000 | 10,000 |

## Matching the paper inputs

The table describes cache files. For Office-Home and BANKING77, the trainer
concatenates train then val before applying the archived federated indices.
For the other four tasks the training pool is the train file alone. Preserve
the cache order and keep the sibling [training/config](../training/config)
directory in place.

- Images are resized directly to 224 × 224 with bicubic interpolation and ImageNet channel normalization. The encoder runs in evaluation mode with its classifier removed. CIFAR-100 features pass through float16 before conversion to float32 to reproduce the original storage precision.
- CIFAR-100 and Food-101 follow TorchVision row order. Office-Home uses one NumPy generator seeded with 441. In domain order Art, Clipart, Product, Real World and sorted class order, permute the class indices from ImageFolder. For each group of size N, take the first `max(1, N // 5)` rows for validation, the next equal number for test, and the rest for train.
- CLINC150 and BANKING77 use alphabetically sorted training labels. BANKING77 reserves 1,003 of 10,003 training rows using proportional class quotas, stable largest-remainder ties and seed 441. Each resulting split retains CSV order. LEDGAR keeps the original row and label order, including the full 100-class vocabulary even though only 99 classes occur in validation.
- Text features are the final hidden state at the CLS position. Batches use dynamic padding and a limit of 64 tokens including special tokens. This truncates 6,793 of the 10,000 LEDGAR test examples. The extractor checks the historical truncation counts for every text split.

The extractor checks weights and text inputs against [reference.json](reference.json),
validates sizes, finite values and label ranges, and compares the training pool's
ordered label digest with the published configuration. Each task's `receipt.json`
records SHA-256 hashes of the new files, class counts, label names and encoder
metadata. The label digest cannot detect swaps within a class or changed image
content. The original image manifests do not provide per-image hashes.

The `features` entries in the reference file identify the original serialized
caches. Rebuilt files can differ bytewise. The release writes CIFAR-100 features
as float32 after rounding, and batches Office-Home images after splitting to
avoid encoding test rows during validation. The original pipeline batched
whole domains first. Device kernels, batch composition and library versions
can also affect floating-point values. The offline tests use small fixtures
and randomly initialized models. They do not establish numerical identity
with all six pretrained feature caches.
