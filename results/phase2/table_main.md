# PARSEC Phase 2 — Main Evaluation Summary Table

> **RAID Contamination Bar:** Runs with `barred_from_raid_ood_claims=True` (e.g. `ext_desklib`) are excluded from RAID OOD headlines and evaluated OOD only on unseen paraphrasers, ESL, and MAGE.

| Run ID                          | RAID Barred        | Clean ID ECE_db | Clean OOD ECE_db | DIPPER ECE_db | MAGE ECE_db | Clean ID TPR at 1pct | DIPPER TPR at 1pct | MAGE TPR at 1pct |
| ------------------------------- | ------------------ | --------------- | ---------------- | ------------- | ----------- | -------------------- | ------------------ | ---------------- |
| `deberta_large_clean_fit_s1337` | no                 | 0.0731          | 0.0785           | 0.0689        | 0.2718      | 0.7430               | 0.5886             | 0.4588           |
| `deberta_large_clean_fit_s2026` | no                 | 0.0523          | 0.0578           | 0.0731        | 0.2626      | 0.7328               | 0.6166             | 0.4718           |
| `deberta_large_clean_fit_s42`   | no                 | 0.1423          | 0.1391           | 0.1710        | 0.3151      | 0.8060               | 0.5866             | 0.5016           |
| `deberta_large_para_aug_s42`    | no                 | 0.0954          | 0.0958           | 0.0700        | 0.3274      | 0.8197               | 0.5652             | 0.5188           |
| `ext_desklib`                   | YES (RAID-trained) | 0.0062          | BARRED           | BARRED        | 0.1132      | 0.8715               | BARRED             | 0.8108           |
| `ext_radar`                     | no                 | 0.1435          | 0.1462           | 0.2073        | 0.1778      | 0.2795               | 0.2398             | 0.4986           |
| `kev_fitted_clean_fit_s1337`    | no                 | 0.0045          | 0.0047           | 0.3298        | 0.1944      | 0.9465               | 0.3871             | 0.5052           |
| `kev_fitted_clean_fit_s2026`    | no                 | 0.0220          | 0.0177           | 0.3769        | 0.1798      | 0.9685               | 0.4611             | 0.7838           |
| `kev_fitted_clean_fit_s42`      | no                 | 0.0527          | 0.0556           | 0.1177        | 0.1782      | 0.9460               | 0.4357             | 0.3954           |
| `kev_fitted_para_aug_s1337`     | no                 | 0.0122          | 0.0192           | 0.1868        | 0.1962      | 0.8772               | 0.4818             | 0.5154           |
| `kev_fitted_para_aug_s2026`     | no                 | 0.0096          | 0.0087           | 0.1895        | 0.1885      | 0.9363               | 0.4655             | 0.5982           |
| `kev_fitted_para_aug_s42`       | no                 | 0.0069          | 0.0089           | 0.1972        | 0.1882      | 0.9570               | 0.5912             | 0.7016           |
| `mbert_large_clean_fit_s1337`   | no                 | 0.0067          | 0.0119           | 0.2835        | 0.2775      | 0.9788               | 0.5743             | 0.7632           |
| `mbert_large_clean_fit_s2026`   | no                 | 0.0048          | 0.0075           | 0.2858        | 0.2435      | 0.9878               | 0.5860             | 0.7644           |
| `mbert_large_clean_fit_s42`     | no                 | 0.0040          | 0.0049           | 0.2553        | 0.2703      | 0.9892               | 0.6609             | 0.8440           |
| `mbert_large_para_aug_s1337`    | no                 | 0.0035          | 0.0057           | 0.2389        | 0.1998      | 0.9768               | 0.5632             | 0.7058           |
| `mbert_large_para_aug_s2026`    | no                 | 0.0055          | 0.0069           | 0.1800        | 0.2240      | 0.9768               | 0.5914             | 0.6284           |
| `mbert_large_para_aug_s42`      | no                 | 0.0056          | 0.0087           | 0.1416        | 0.2112      | 0.9848               | 0.6603             | 0.7376           |
| `zs_surprisal`                  | no                 | 0.2469          | 0.2335           | 0.1646        | 0.1214      | 0.4750               | 0.5558             | 0.2874           |

## Dual Raw vs. Inference-NFKC Unicode Normalization Audit (eval_unicode_norm, P0-2)

| Run ID                          | Attack           | n_paired | Raw ECE_db | NFKC ECE_db | Delta ECE_db | Raw TPR at 1pct | NFKC TPR at 1pct | Delta TPR at 1pct |
| ------------------------------- | ---------------- | -------- | ---------- | ----------- | ------------ | --------------- | ---------------- | ----------------- |
| `deberta_large_clean_fit_s1337` | homoglyph        | 1100     | 0.1799     | 0.1803      | 0.0004       | 0.0029          | 0.0029           | 0.0000            |
| `deberta_large_clean_fit_s1337` | zero_width_space | 1100     | 0.0791     | 0.0464      | -0.0327      | 0.0000          | 0.7757           | 0.7757            |
| `deberta_large_clean_fit_s1337` | combined         | 2200     | 0.0862     | 0.0744      | -0.0118      | 0.0014          | 0.3893           | 0.3879            |
| `deberta_large_clean_fit_s2026` | homoglyph        | 1100     | 0.2001     | 0.2010      | 0.0009       | 0.0014          | 0.0014           | 0.0000            |
| `deberta_large_clean_fit_s2026` | zero_width_space | 1100     | 0.0177     | 0.0243      | 0.0067       | 0.0000          | 0.7543           | 0.7543            |
| `deberta_large_clean_fit_s2026` | combined         | 2200     | 0.0891     | 0.0900      | 0.0009       | 0.0007          | 0.3779           | 0.3771            |
| `deberta_large_clean_fit_s42`   | homoglyph        | 1100     | 0.1577     | 0.1572      | -0.0006      | 0.0043          | 0.0043           | 0.0000            |
| `deberta_large_clean_fit_s42`   | zero_width_space | 1100     | 0.0404     | 0.0909      | 0.0505       | 0.0000          | 0.8029           | 0.8029            |
| `deberta_large_clean_fit_s42`   | combined         | 2200     | 0.0685     | 0.0649      | -0.0036      | 0.0021          | 0.4036           | 0.4014            |
| `deberta_large_para_aug_s42`    | homoglyph        | 1100     | 0.0766     | 0.0765      | -0.0001      | 0.0857          | 0.0857           | 0.0000            |
| `deberta_large_para_aug_s42`    | zero_width_space | 1100     | 0.0980     | 0.0574      | -0.0406      | 0.0086          | 0.8386           | 0.8300            |
| `deberta_large_para_aug_s42`    | combined         | 2200     | 0.0791     | 0.0666      | -0.0125      | 0.0471          | 0.4621           | 0.4150            |
| `ext_desklib`                   | homoglyph        | 1100     | 0.2204     | 0.2194      | -0.0011      | 0.9057          | 0.9029           | -0.0029           |
| `ext_desklib`                   | zero_width_space | 1100     | 0.2314     | 0.0151      | -0.2162      | 0.9114          | 0.9086           | -0.0029           |
| `ext_desklib`                   | combined         | 2200     | 0.2273     | 0.1091      | -0.1181      | 0.9086          | 0.9057           | -0.0029           |
| `ext_radar`                     | homoglyph        | 1100     | 0.2101     | 0.2099      | -0.0002      | 0.0029          | 0.0029           | 0.0000            |
| `ext_radar`                     | zero_width_space | 1100     | 0.0871     | 0.1841      | 0.0970       | 0.0014          | 0.3014           | 0.3000            |
| `ext_radar`                     | combined         | 2200     | 0.1513     | 0.1983      | 0.0470       | 0.0021          | 0.1521           | 0.1500            |
| `kev_fitted_clean_fit_s1337`    | homoglyph        | 1100     | 0.0648     | 0.0627      | -0.0022      | 0.8043          | 0.8057           | 0.0014            |
| `kev_fitted_clean_fit_s1337`    | zero_width_space | 1100     | 0.1121     | 0.0130      | -0.0991      | 0.8586          | 0.9557           | 0.0971            |
| `kev_fitted_clean_fit_s1337`    | combined         | 2200     | 0.0899     | 0.0315      | -0.0584      | 0.8314          | 0.8807           | 0.0493            |
| `kev_fitted_clean_fit_s2026`    | homoglyph        | 1100     | 0.0750     | 0.0760      | 0.0010       | 0.8700          | 0.8700           | 0.0000            |
| `kev_fitted_clean_fit_s2026`    | zero_width_space | 1100     | 0.0547     | 0.0247      | -0.0301      | 0.9657          | 0.9671           | 0.0014            |
| `kev_fitted_clean_fit_s2026`    | combined         | 2200     | 0.0595     | 0.0509      | -0.0086      | 0.9179          | 0.9186           | 0.0007            |
| `kev_fitted_clean_fit_s42`      | homoglyph        | 1100     | 0.1765     | 0.1764      | -0.0001      | 0.6729          | 0.6729           | 0.0000            |
| `kev_fitted_clean_fit_s42`      | zero_width_space | 1100     | 0.2572     | 0.0398      | -0.2174      | 0.1629          | 0.9500           | 0.7871            |
| `kev_fitted_clean_fit_s42`      | combined         | 2200     | 0.2185     | 0.1103      | -0.1082      | 0.4179          | 0.8114           | 0.3936            |
| `kev_fitted_para_aug_s1337`     | homoglyph        | 1100     | 0.1213     | 0.1212      | -0.0001      | 0.2386          | 0.2386           | 0.0000            |
| `kev_fitted_para_aug_s1337`     | zero_width_space | 1100     | 0.1984     | 0.0129      | -0.1855      | 0.1971          | 0.8757           | 0.6786            |
| `kev_fitted_para_aug_s1337`     | combined         | 2200     | 0.1424     | 0.0663      | -0.0760      | 0.2179          | 0.5571           | 0.3393            |
| `kev_fitted_para_aug_s2026`     | homoglyph        | 1100     | 0.0392     | 0.0400      | 0.0007       | 0.7714          | 0.7743           | 0.0029            |
| `kev_fitted_para_aug_s2026`     | zero_width_space | 1100     | 0.1296     | 0.0092      | -0.1204      | 0.5486          | 0.9429           | 0.3943            |
| `kev_fitted_para_aug_s2026`     | combined         | 2200     | 0.0567     | 0.0205      | -0.0362      | 0.6600          | 0.8586           | 0.1986            |
| `kev_fitted_para_aug_s42`       | homoglyph        | 1100     | 0.0615     | 0.0593      | -0.0022      | 0.8800          | 0.8786           | -0.0014           |
| `kev_fitted_para_aug_s42`       | zero_width_space | 1100     | 0.2488     | 0.0087      | -0.2401      | 0.9357          | 0.9743           | 0.0386            |
| `kev_fitted_para_aug_s42`       | combined         | 2200     | 0.1421     | 0.0292      | -0.1130      | 0.9079          | 0.9264           | 0.0186            |
| `mbert_large_clean_fit_s1337`   | homoglyph        | 1100     | 0.0947     | 0.0937      | -0.0010      | 0.9529          | 0.9529           | 0.0000            |
| `mbert_large_clean_fit_s1337`   | zero_width_space | 1100     | 0.1465     | 0.0097      | -0.1368      | 0.4586          | 0.9871           | 0.5286            |
| `mbert_large_clean_fit_s1337`   | combined         | 2200     | 0.0611     | 0.0505      | -0.0106      | 0.7057          | 0.9700           | 0.2643            |
| `mbert_large_clean_fit_s2026`   | homoglyph        | 1100     | 0.1876     | 0.1875      | -0.0001      | 0.9857          | 0.9857           | 0.0000            |
| `mbert_large_clean_fit_s2026`   | zero_width_space | 1100     | 0.0737     | 0.0103      | -0.0634      | 0.8557          | 0.9900           | 0.1343            |
| `mbert_large_clean_fit_s2026`   | combined         | 2200     | 0.1013     | 0.0948      | -0.0065      | 0.9207          | 0.9879           | 0.0671            |
| `mbert_large_clean_fit_s42`     | homoglyph        | 1100     | 0.1496     | 0.1489      | -0.0008      | 0.7529          | 0.7543           | 0.0014            |
| `mbert_large_clean_fit_s42`     | zero_width_space | 1100     | 0.2734     | 0.0095      | -0.2638      | 0.3200          | 0.9957           | 0.6757            |
| `mbert_large_clean_fit_s42`     | combined         | 2200     | 0.2085     | 0.0705      | -0.1380      | 0.5364          | 0.8750           | 0.3386            |
| `mbert_large_para_aug_s1337`    | homoglyph        | 1100     | 0.1602     | 0.1602      | 0.0000       | 0.9643          | 0.9643           | 0.0000            |
| `mbert_large_para_aug_s1337`    | zero_width_space | 1100     | 0.1538     | 0.0105      | -0.1433      | 0.3357          | 0.9857           | 0.6500            |
| `mbert_large_para_aug_s1337`    | combined         | 2200     | 0.1160     | 0.0807      | -0.0353      | 0.6500          | 0.9750           | 0.3250            |
| `mbert_large_para_aug_s2026`    | homoglyph        | 1100     | 0.1131     | 0.1140      | 0.0010       | 0.6671          | 0.6671           | 0.0000            |
| `mbert_large_para_aug_s2026`    | zero_width_space | 1100     | 0.5553     | 0.0079      | -0.5473      | 0.0014          | 0.9786           | 0.9771            |
| `mbert_large_para_aug_s2026`    | combined         | 2200     | 0.3239     | 0.0582      | -0.2657      | 0.3343          | 0.8229           | 0.4886            |
| `mbert_large_para_aug_s42`      | homoglyph        | 1100     | 0.1156     | 0.1157      | 0.0001       | 0.6814          | 0.6814           | 0.0000            |
| `mbert_large_para_aug_s42`      | zero_width_space | 1100     | 0.3649     | 0.0083      | -0.3566      | 0.1143          | 0.9957           | 0.8814            |
| `mbert_large_para_aug_s42`      | combined         | 2200     | 0.2407     | 0.0566      | -0.1841      | 0.3979          | 0.8386           | 0.4407            |
| `zs_surprisal`                  | homoglyph        | 1100     | 0.2032     | 0.2032      | 0.0000       | 0.0829          | 0.0829           | 0.0000            |
| `zs_surprisal`                  | zero_width_space | 1100     | 0.1470     | 0.2245      | 0.0775       | 0.3171          | 0.4986           | 0.1814            |
| `zs_surprisal`                  | combined         | 2200     | 0.1789     | 0.1840      | 0.0051       | 0.2000          | 0.2907           | 0.0907            |
