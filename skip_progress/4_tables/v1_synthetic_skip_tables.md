# Learned high-frequency skips (S0, S1) vs. M2 repair (T0_M2g)

Source: `/data/cvpj_work/textfix/work/metrics_hf, /data/cvpj_work/textfix/work/metrics_hf_s1`. Mean within each video first, then equal weight over videos; `mean` = mean over styles.
Videos per style: composition_vii 6, grande_jatte 6, great_wave 6, starry_night 6, the_scream 6, water_lilies 6.
Variants missing: none.

## Readability 1-NED

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 0.916 | 0.916 | 0.916 | 0.916 | 0.916 | 0.916 | 0.916 |
| T0_M2g | 0.762 | 0.841 | 0.743 | 0.821 | 0.861 | 0.844 | 0.812 |
| S0_M2g | 0.828 | 0.883 | 0.840 | 0.861 | 0.894 | 0.871 | 0.863 |
| S1_M2g | 0.785 | 0.847 | 0.741 | 0.806 | 0.869 | 0.844 | 0.815 |
| T0_M2g (published) | 0.762 | 0.842 | 0.745 | 0.820 | 0.861 | 0.845 | 0.812 |
| ORIG (published) |  |  |  |  |  |  | 0.917 |

## Word accuracy (exact)

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 0.771 | 0.771 | 0.771 | 0.771 | 0.771 | 0.771 | 0.771 |
| T0_M2g | 0.455 | 0.581 | 0.384 | 0.551 | 0.663 | 0.589 | 0.537 |
| S0_M2g | 0.590 | 0.695 | 0.611 | 0.655 | 0.722 | 0.674 | 0.658 |
| S1_M2g | 0.530 | 0.619 | 0.483 | 0.572 | 0.666 | 0.617 | 0.581 |

## Small-text 1-NED (h < 32 px)

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 0.943 | 0.943 | 0.943 | 0.943 | 0.943 | 0.943 | 0.943 |
| T0_M2g | 0.694 | 0.820 | 0.673 | 0.778 | 0.851 | 0.832 | 0.774 |
| S0_M2g | 0.803 | 0.885 | 0.823 | 0.842 | 0.899 | 0.867 | 0.853 |
| S1_M2g | 0.747 | 0.828 | 0.673 | 0.755 | 0.861 | 0.824 | 0.781 |

## d_out (vs. AesFA, outside text)

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 63.562 | 51.687 | 84.745 | 59.923 | 55.994 | 55.175 | 61.848 |
| T0_M2g | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| S0_M2g | 7.041 | 4.249 | 5.424 | 6.037 | 3.911 | 3.900 | 5.094 |
| S1_M2g | 8.699 | 4.713 | 5.720 | 7.062 | 4.495 | 7.908 | 6.433 |

## d_in (vs. AesFA, inside text)

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 48.244 | 40.135 | 60.582 | 50.565 | 47.890 | 51.435 | 49.808 |
| T0_M2g | 6.541 | 4.516 | 7.205 | 5.100 | 5.481 | 5.702 | 5.758 |
| S0_M2g | 18.574 | 12.725 | 20.967 | 17.107 | 14.842 | 12.178 | 16.066 |
| S1_M2g | 28.132 | 16.901 | 24.070 | 21.107 | 15.889 | 18.998 | 20.849 |

## tw_txt (temporal error, text)

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 6.328 | 6.328 | 6.328 | 6.328 | 6.328 | 6.328 | 6.328 |
| T0_M2g | 19.263 | 11.070 | 15.405 | 13.285 | 7.651 | 8.753 | 12.571 |
| S0_M2g | 17.406 | 9.648 | 12.411 | 11.622 | 7.046 | 7.703 | 10.973 |
| S1_M2g | 20.611 | 11.562 | 16.451 | 13.490 | 8.684 | 9.531 | 13.388 |

## tw_all (temporal error, whole frame)

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | mean |
|---|---|---|---|---|---|---|---|
| ORIG | 3.162 | 3.162 | 3.162 | 3.162 | 3.162 | 3.162 | 3.162 |
| T0_M2g | 27.515 | 13.654 | 13.417 | 17.299 | 8.534 | 7.566 | 14.664 |
| S0_M2g | 27.259 | 13.450 | 13.045 | 16.829 | 8.457 | 7.389 | 14.405 |
| S1_M2g | 27.750 | 13.734 | 13.613 | 17.054 | 8.729 | 8.406 | 14.881 |

## Videos where the first variant has higher 1-NED

|  | composition_vii | grande_jatte | great_wave | starry_night | the_scream | water_lilies | total |
|---|---|---|---|---|---|---|---|
| S1_M2g > T0_M2g | 3/6 | 4/6 | 3/6 | 3/6 | 3/6 | 3/6 | 19/36 |
| S1_M2g > S0_M2g | 0/6 | 1/6 | 1/6 | 1/6 | 1/6 | 2/6 | 6/36 |
| S0_M2g > T0_M2g | 5/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 35/36 |


