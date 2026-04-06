# Section 3.7 Hybrid Model Suite Rigorous Result Report

## Experimental Setup

The hybrid-model comparison was executed on the same leakage-safe Section 3.7 dataset definition used in the main study. The final analysis set contained 12,411 student records, 27 predictors (22 static and 5 academic), and 18 analysis classes after merging four ultra-rare pathways into `OTHER_RARE`. All five hybrid architectures were evaluated under a common 5-fold stratified cross-validation design with three deep-learning seeds per fold for the neural branches.

## Main Results

The strongest overall model on the primary metric was the Neural + Gradient Boosting Ensemble, which achieved Macro-F1 = 0.0888 with 95% CI [0.0840, 0.0944]. The best standalone neural architecture was the Wide & Deep Hybrid with Macro-F1 = 0.0720, and it also achieved the highest Balanced Accuracy = 0.1892 among the entire hybrid suite. The original Section 3.7 proposed hybrid reproduced its previous performance level closely, with Macro-F1 = 0.0594 and Balanced Accuracy = 0.1590.

| Model | Macro-F1 | 95% CI | Balanced Accuracy | Macro Precision | Accuracy | Mean Train Time (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Neural + Gradient Boosting Ensemble | 0.0888 | [0.0840, 0.0944] | 0.1035 | 0.0863 | 0.3173 | 32.98 |
| Wide & Deep Hybrid | 0.0720 | [0.0691, 0.0748] | 0.1892 | 0.0957 | 0.1527 | 5.23 |
| MLP + 1D-CNN Hybrid | 0.0605 | [0.0563, 0.0651] | 0.1355 | 0.0864 | 0.1669 | 8.40 |
| Proposed Hybrid | 0.0594 | [0.0545, 0.0626] | 0.1590 | 0.0831 | 0.1704 | 10.49 |
| TabTransformer + MLP Hybrid | 0.0547 | [0.0490, 0.0609] | 0.1037 | 0.0886 | 0.2324 | 33.55 |

## Statistical Comparisons

Fold-level Wilcoxon tests showed that the Wide & Deep Hybrid significantly outperformed the Proposed Hybrid on Macro-F1 (mean difference = 0.0125, p = 0.03125). The Neural + Gradient Boosting Ensemble also significantly outperformed the Proposed Hybrid (mean difference = 0.0293, p = 0.03125) and remained significantly stronger than the other alternative hybrids. By contrast, the MLP + 1D-CNN Hybrid was only marginally higher than the Proposed Hybrid and did not achieve statistical support (p = 0.31250), while the TabTransformer + MLP Hybrid did not improve on the Proposed Hybrid.

| Comparison | Mean Macro-F1 Difference | p-value |
| --- | ---: | ---: |
| wide_deep_hybrid > proposed_hybrid | 0.0125 | 0.03125 |
| mlp_1dcnn_hybrid > proposed_hybrid | 0.0011 | 0.31250 |
| tabtransformer_mlp_hybrid > proposed_hybrid | -0.0047 | 0.68750 |
| neural_gb_hybrid_ensemble > proposed_hybrid | 0.0293 | 0.03125 |
| neural_gb_hybrid_ensemble > wide_deep_hybrid | 0.0168 | 0.03125 |
| neural_gb_hybrid_ensemble > mlp_1dcnn_hybrid | 0.0282 | 0.03125 |
| neural_gb_hybrid_ensemble > tabtransformer_mlp_hybrid | 0.0340 | 0.03125 |

## Model Behavior and Error Patterns

The soft-voting weight on the neural branch varied from 0.1 to 0.9, with a mean selected alpha of 0.55. This indicates that the best-performing ensemble benefited from adaptive combination rather than relying exclusively on either branch. The confusion matrices and row-normalized heat maps show that all models still struggled with the dominant pathway boundaries, especially between Industrial Engineering and Civil Engineering, but the error patterns differed substantively across architectures.
- **Proposed Hybrid:** INDUSTRIAL ENGINEERING -> CHEMICAL ENGINEERING (1133); CIVIL ENGINEERING -> CHEMICAL ENGINEERING (667); CIVIL ENGINEERING -> INDUSTRIAL ENGINEERING (658).
- **Wide & Deep Hybrid:** INDUSTRIAL ENGINEERING -> CHEMICAL ENGINEERING (608); INDUSTRIAL ENGINEERING -> MECHATRONICS ENGINEERING (539); CIVIL ENGINEERING -> INDUSTRIAL ENGINEERING (488).
- **Neural + Gradient Boosting Ensemble:** INDUSTRIAL ENGINEERING -> CIVIL ENGINEERING (1048); CIVIL ENGINEERING -> INDUSTRIAL ENGINEERING (1001); INDUSTRIAL ENGINEERING -> CHEMICAL ENGINEERING (807).

## Figure and Table Outputs

- `figures/hybrid_models_performance_overview_highres.png`
- `figures/deep_hybrid_training_curves_comparison_highres.png`
- `figures/ensemble_alpha_tuning_by_fold_highres.png`
- `figures/hybrid_models_confusion_matrix_heatmap_comparison_highres.png`
- `figures/hybrid_models_actual_vs_predicted_distribution_highres.png`
- `tables/combined_summary.csv`
- `tables/pairwise_comparisons.csv`
- `tables/selected_class_level_metrics.csv`
- `tables/top_confusion_pairs_selected_models.csv`

## Thesis-Safe Conclusion

The hybrid-suite experiment shows that the original Section 3.7 Proposed Hybrid is a defensible architecture, but it is not the strongest hybrid design on this dataset. Under the common leakage-safe evaluation protocol, the best results were achieved by the Neural + Gradient Boosting Ensemble, followed by the Wide & Deep Hybrid. The evidence therefore supports two defensible conclusions: first, hybrid modelling remains valuable for educational pathway prediction; second, within this dataset, stronger performance is obtained when the neural architecture is paired either with a simpler wide-deep tabular design or with a boosting-based ensemble rather than relying solely on the original Causal TCN + Uni-LSTM fusion architecture.
