_Dilatih di NVIDIA GeForce RTX 4090 (RunPod). Hiperparameter: embedding 10 epoch/batch 64, reranker 5 epoch/batch 32, QLoRA Qwen/Qwen2.5-3B-Instruct maks. 5 epoch (early stopping)._

### Tabel A. Kinerja pencarian pada data uji

|                                     |   Recall@1 |   Recall@3 |   Recall@5 |   Recall@10 |   MRR@10 |   nDCG@10 |
|:------------------------------------|-----------:|-----------:|-----------:|------------:|---------:|----------:|
| BM25                                |      0.36  |      0.664 |      0.757 |       0.86  |    0.531 |     0.611 |
| Dense base-128                      |      0.234 |      0.449 |      0.509 |       0.57  |    0.349 |     0.403 |
| Hybrid base-128                     |      0.35  |      0.551 |      0.626 |       0.724 |    0.468 |     0.529 |
| Dense base-512                      |      0.178 |      0.364 |      0.416 |       0.579 |    0.294 |     0.361 |
| Hybrid base-512                     |      0.299 |      0.537 |      0.64  |       0.794 |    0.449 |     0.531 |
| Dense FT-512                        |      0.266 |      0.491 |      0.565 |       0.729 |    0.397 |     0.476 |
| Hybrid FT-512                       |      0.364 |      0.636 |      0.78  |       0.864 |    0.528 |     0.609 |
| Hybrid FT-512 (RRF dari val)        |      0.425 |      0.706 |      0.776 |       0.883 |    0.576 |     0.651 |
| Hybrid FT-512 + reranker pretrained |      0.425 |      0.687 |      0.762 |       0.869 |    0.573 |     0.645 |
| Hybrid FT-512 + reranker fine-tuned |      0.505 |      0.706 |      0.771 |       0.879 |    0.619 |     0.681 |

**Waktu tambahan reranker per query (CPU pod RunPod; ukur ulang di laptop)**

- Hybrid + reranker pretrained: 8.31 detik/query
- Hybrid + reranker fine-tuned: 8.34 detik/query

### Tabel B. Selisih nDCG@10 per-query (paired bootstrap per dokumen, 2000 resampel)

| sebelum                      | sesudah                      |   delta nDCG@10 | CI95             |   n query | signifikan   |
|:-----------------------------|:-----------------------------|----------------:|:-----------------|----------:|:-------------|
| BM25                         | Hybrid FT-512                |          -0.001 | [-0.038, +0.036] |       214 | False        |
| Hybrid base-128              | Hybrid base-512              |           0.002 | [-0.063, +0.063] |       214 | False        |
| Hybrid base-512              | Hybrid FT-512                |           0.078 | [+0.037, +0.117] |       214 | True         |
| Dense base-512               | Dense FT-512                 |           0.114 | [+0.054, +0.171] |       214 | True         |
| Hybrid (tanpa reranker)      | Hybrid + reranker pretrained |           0.035 | [-0.014, +0.080] |       214 | False        |
| Hybrid (tanpa reranker)      | Hybrid + reranker fine-tuned |           0.071 | [+0.011, +0.130] |       214 | True         |
| Hybrid + reranker pretrained | Hybrid + reranker fine-tuned |           0.036 | [-0.002, +0.072] |       214 | False        |

### Tabel C. Kualitas jawaban pada data uji (x̄ ± s; selisih berpasangan dengan CI95 bootstrap)

| metrik                                     | dasar (x̄ ± s)    | fine-tuned (x̄ ± s)   |   perubahan % | CI95 selisih       |   n | signifikan   |
|:-------------------------------------------|:-----------------|:---------------------|--------------:|:-------------------|----:|:-------------|
| ROUGE-L F1                                 | 0.421 ± 0.090    | 0.394 ± 0.088        |        -6.402 | [-0.068, +0.010]   |  24 | False        |
| Kepatuhan format (skor)                    | 1.000 ± 0.000    | 1.000 ± 0.000        |         0     | [+0.000, +0.000]   |  12 | False        |
| Format lengkap (proporsi)                  | 1.000 ± 0.000    | 1.000 ± 0.000        |         0     | [+0.000, +0.000]   |  12 | False        |
| Validitas sitasi                           | 1.000 ± 0.000    | nan ± nan            |       nan     | [+nan, +nan]       |   0 | False        |
| Cakupan sitasi                             | 0.042 ± 0.204    | 0.000 ± 0.000        |      -100     | [-0.125, +0.000]   |  24 | False        |
| Groundedness                               | 0.558 ± 0.242    | 0.599 ± 0.262        |         7.416 | [-0.073, +0.148]   |  24 | False        |
| Panjang jawaban (kata)                     | 204.833 ± 42.321 | 205.208 ± 67.328     |         0.183 | [-22.626, +33.222] |  24 | False        |
| Waktu generasi (detik, RTX 4090 per batch) | 3.301 ± 0.550    | 6.181 ± 1.489        |        87.267 | [+2.206, +3.560]   |  24 | True         |