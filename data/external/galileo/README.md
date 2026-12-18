# Galileo pretrained encoders

Pretrained Galileo encoder weights (Tseng et al., 2025, arXiv:2502.09356), used as the backbone for land cover
fine-tuning (package `tomer_peled_mgi_thesis.training`, notebook `notebooks/model_training/3.03-tp-galileo-training.ipynb`).

- Source: HuggingFace model repository `nasaharvest/galileo`, revision `f039dd5dde966a931baeda47eb680fa89b253e4e`
  (code: https://github.com/nasaharvest/galileo)
- Retrieved: 2026-12-10
- License: MIT (Galileo repository)
- Files: `models/{nano,tiny,base}/config.json` and `encoder.pt` only (the pretraining decoders and target encoders are
  not needed for fine-tuning). Sizes: nano 4 MB (0.8M params), tiny 23 MB (5.3M), base 346 MB (85M).
- `config/normalization.json`: Galileo's pretraining band statistics (mean/std per band, keyed by the number of
  bands of each tensor), from https://github.com/nasaharvest/galileo/blob/0f0b5b95ac81acef4b74cf4686dc877202f4541b/config/normalization.json
  (the Galileo commit the input download code follows); used by the training loader's `Normalizer`.
- Loaded with `tomer_peled_mgi_thesis.single_file_galileo.Encoder.load_from_folder(folder, device)`.

Reproduce:

```bash
pixi run python -c "from huggingface_hub import snapshot_download; snapshot_download('nasaharvest/galileo', revision='f039dd5dde966a931baeda47eb680fa89b253e4e', local_dir='data/external/galileo', allow_patterns=[f'models/{s}/{f}' for s in ('nano','tiny','base') for f in ('config.json','encoder.pt')])"
```

```bash
curl -L -o data/external/galileo/config/normalization.json https://raw.githubusercontent.com/nasaharvest/galileo/0f0b5b95ac81acef4b74cf4686dc877202f4541b/config/normalization.json
```
