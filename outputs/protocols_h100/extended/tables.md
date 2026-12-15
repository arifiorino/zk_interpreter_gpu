# Larger lengths

Median wall time in milliseconds. The 2²² column uses the repeat sweep where available. All other 2²² entries come from the original comparison. A dash means no verified measurement. An asterisk marks a lower-memory prover configuration. See [methods](../../../benchmarks/protocols/README.md), [per-run ranges](run_summary.csv) and [trial data](samples.csv).

## Proof generation

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 | 2^26 | 2^27 | 2^28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlashProve, GPU rounds | 417.5517 | 561.1174 | 696.2843 | 997.5777 | 1,588.5697⁎ | — | — |
| TensorZKP, adapted | 212.3889 | 395.9924 | 773.1092 | 1,545.4199 | 4,692.6350⁎ | — | — |
| MegaZK | 322.8351 | 1,606.0845 | 2,820.7224 | 5,393.9465 | — | — | — |
| Halo2-GPU, one public product | 1,367.9637 | 3,638.9691 | 7,117.6795⁎ | — | — | — | — |
| Proof of SQL, one public product | 7,238.1218 | 14,041.9235 | 28,127.3346 | 56,882.2409 | 110,617.5859 | 200,693.4998 | 445,712.9738 |
| cuZK, specialized | 1,520.3452 | 20,241.4884 | 28,697.1773⁎ | — | — | — | — |
| Halo2, CPU | 258,235.7091 | 510,809.3924 | — | — | — | — | — |
| FlashProve, original product example | 5,287.5158 | 11,442.2764 | 23,315.0880 | 47,067.3833 | — | — | — |
| Halo2-GPU, no public result | 1,206.8189 | 3,562.1867 | — | — | — | — | — |
| Proof of SQL, all products returned | 5,701.0185 | 11,110.1729 | 21,765.6657 | 44,531.6927 | 87,729.8802 | — | — |

## Quotient stage within the proof

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| MegaZK | 70.1691 | 402.0825 | 619.0825 | 1,076.4544 |
| Halo2-GPU, one public product | 73.6182 | 379.2802 | 747.2267⁎ | — |
| Halo2, CPU | 4,518.7745 | 8,792.9756 | — | — |
| Halo2-GPU, no public result | 58.8193 | 302.1644 | — | — |

## Isolated multiplication quotient

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| MegaZK | 1.6424 | 37.8540 | 42.2517 | 106.0487 |
| cuZK | 87.8731 | 804.4577 | 1,009.1212 | — |
| Halo2, CPU | 4,922.5509 | — | — | — |
| Halo2-GPU | 13.4066 | 58.5914 | 130.9931 | 389.4924 |
| ICICLE | 17.1927 | 83.7407 | 167.1311 | 371.9098 |

## Elementwise multiplication

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| MegaZK | 0.0416 | 0.4750 | 0.9819 | 1.1994 |
| Halo2, CPU | 12.1096 | — | — | — |
| Halo2-GPU | 0.1447 | 0.6876 | 1.2606 | 1.7899 |
| ICICLE | 0.1726 | 1.2245 | 2.3684 | 3.2512 |

## MSM with inputs resident

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| cuZK | 145.2072 | 2,975.1086 | 3,364.8259 | — |
| Halo2, CPU | 3,424.0909 | — | — | — |
| Halo2-GPU | 38.6218 | 146.1834 | 273.3946 | 485.8398 |
| ICICLE | 35.2607 | 137.6895 | 242.6207 | 464.5989 |

## MSM from host memory

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| Halo2-GPU | 83.1070 | 230.3215 | 453.9134 | 855.7947 |
| ICICLE | 82.6235 | 221.5130 | 431.0548 | 851.6127 |
| Blitzar | 319.4580 | 1,000.7353 | 1,999.7722 | 3,754.7128 |

## Forward NTT with inputs resident

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| MegaZK | 0.2078 | 3.4231 | 5.3877 | 13.3349 |
| cuZK | 9.7528 | 86.0069 | 111.2425 | — |
| Halo2, CPU | 672.5005 | — | — | — |
| Halo2-GPU | 1.7701 | 7.9558 | 16.9392 | 53.0504 |
| ICICLE | 2.3381 | 11.0897 | 20.9748 | 51.9636 |

## Forward NTT from host memory

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| MegaZK | 4.3794 | 15.4057 | 26.1986 | 59.4014 |
| Halo2-GPU | 24.0289 | 54.6858 | 105.4083 | 232.7131 |
| ICICLE | 25.6494 | 56.3225 | 113.1588 | 235.3978 |

## Forward coset NTT with inputs resident

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| FlashProve | 0.3582 | 2.6968 | 3.2434 | 6.8952 |

## Forward coset NTT from host memory

| Implementation | 2^22 | 2^23 | 2^24 | 2^25 |
|---|---:|---:|---:|---:|
| FlashProve | 4.6484 | 13.1049 | 26.1280 | 52.3995 |
