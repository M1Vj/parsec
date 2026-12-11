# PARSEC Phase 2 — ESL Fairness & Native-Academic Negative Control (H3a)

| Run ID                          | Variant               | K_sel | Worst ESL Grp | Worst ESL FPR | Max-Min Gap | Ref Gap | ESL Abstain | NegCtrl Abstain | NegCtrl FPR | Clean AI TPR |
| ------------------------------- | --------------------- | ----- | ------------- | ------------- | ----------- | ------- | ----------- | --------------- | ----------- | ------------ |
| `deberta_large_clean_fit_s1337` | global_split          | 1     | cefr_C_edited | 0.1688        | 0.1488      | 0.0496  | 0.7277      | 0.7529          | 0.0993      | 0.7135       |
| `deberta_large_clean_fit_s1337` | length_mcp_2505_05084 | len   | cefr_C_edited | 0.1247        | 0.1170      | 0.0812  | 0.8245      | 0.8675          | 0.0371      | 0.6449       |
| `deberta_large_clean_fit_s1337` | ss_mcp_h3a            | 1     | cefr_C_edited | 0.1688        | 0.1488      | 0.0496  | 0.7277      | 0.7529          | 0.0993      | 0.7135       |
| `deberta_large_clean_fit_s1337` | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0701        | 0.0701      | 0.0489  | 0.9627      | 0.8874          | 0.0199      | 0.7077       |
| `deberta_large_clean_fit_s1337` | ss_wcp_full           | 1     | cefr_C_edited | 0.0701        | 0.0701      | 0.0489  | 0.9627      | 0.8874          | 0.0199      | 0.7077       |
| `deberta_large_clean_fit_s2026` | global_split          | 1     | cefr_C_edited | 0.1961        | 0.1761      | 0.0621  | 0.7097      | 0.7414          | 0.1106      | 0.6986       |
| `deberta_large_clean_fit_s2026` | length_mcp_2505_05084 | len   | cefr_C_edited | 0.1805        | 0.1805      | 0.1345  | 0.8049      | 0.8548          | 0.0387      | 0.6418       |
| `deberta_large_clean_fit_s2026` | ss_mcp_h3a            | 1     | cefr_C_edited | 0.1961        | 0.1761      | 0.0621  | 0.7097      | 0.7414          | 0.1106      | 0.6986       |
| `deberta_large_clean_fit_s2026` | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0169        | 0.0169      | 0.0124  | 0.9667      | 0.9319          | 0.0050      | 0.5389       |
| `deberta_large_clean_fit_s2026` | ss_wcp_full           | 1     | cefr_C_edited | 0.0169        | 0.0169      | 0.0124  | 0.9667      | 0.9319          | 0.0050      | 0.5389       |
| `deberta_large_clean_fit_s42`   | global_split          | 1     | cefr_C_edited | 0.1065        | 0.1065      | 0.0522  | 0.3611      | 0.3943          | 0.0465      | 0.7820       |
| `deberta_large_clean_fit_s42`   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.1117        | 0.1117      | 0.1019  | 0.5544      | 0.5824          | 0.0101      | 0.7110       |
| `deberta_large_clean_fit_s42`   | ss_mcp_h3a            | 1     | cefr_C_edited | 0.1065        | 0.1065      | 0.0522  | 0.3611      | 0.3943          | 0.0465      | 0.7820       |
| `deberta_large_clean_fit_s42`   | ps_wcp_h3b            | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1062  | 0.7131      | 0.8073          | 0.0582      | 0.8337       |
| `deberta_large_clean_fit_s42`   | ss_wcp_full           | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1062  | 0.7131      | 0.8073          | 0.0582      | 0.8337       |
| `deberta_large_para_aug_s42`    | global_split          | 1     | cefr_C_edited | 0.3961        | 0.3723      | 0.1376  | 0.7064      | 0.6033          | 0.2139      | 0.8300       |
| `deberta_large_para_aug_s42`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.3519        | 0.3436      | 0.2122  | 0.7812      | 0.7410          | 0.1162      | 0.7761       |
| `deberta_large_para_aug_s42`    | ss_mcp_h3a            | 1     | cefr_C_edited | 0.3961        | 0.3723      | 0.1376  | 0.7064      | 0.6033          | 0.2139      | 0.8300       |
| `deberta_large_para_aug_s42`    | ps_wcp_h3b            | 1     | cefr_C_edited | 0.2987        | 0.2924      | 0.1260  | 0.8428      | 0.7016          | 0.1436      | 0.7804       |
| `deberta_large_para_aug_s42`    | ss_wcp_full           | 1     | cefr_C_edited | 0.2987        | 0.2924      | 0.1260  | 0.8428      | 0.7016          | 0.1436      | 0.7804       |
| `ext_desklib`                   | global_split          | 1     | cefr_C_edited | 0.2857        | 0.2857      | 0.2762  | 0.4836      | 0.4495          | 0.0097      | 0.8844       |
| `ext_desklib`                   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.2247        | 0.2198      | 0.2152  | 0.7065      | 0.6943          | 0.0093      | 0.7835       |
| `ext_desklib`                   | ss_mcp_h3a            | 1     | cefr_C_edited | 0.2857        | 0.2857      | 0.2762  | 0.4836      | 0.4495          | 0.0097      | 0.8844       |
| `ext_desklib`                   | ps_wcp_h3b            | 1     | cefr_A_edited | 0.4119        | 0.3919      | 0.3841  | 0.6844      | 0.7141          | 0.0266      | 0.9179       |
| `ext_desklib`                   | ss_wcp_full           | 1     | cefr_A_edited | 0.4119        | 0.3919      | 0.3841  | 0.6844      | 0.7141          | 0.0266      | 0.9179       |
| `ext_radar`                     | global_split          | 1     | cefr_A_edited | 0.5364        | 0.5364      | 0.5189  | 0.8851      | 0.9847          | 0.0143      | 0.2534       |
| `ext_radar`                     | length_mcp_2505_05084 | len   | cefr_C_edited | 0.2494        | 0.2294      | 0.1319  | 0.8568      | 0.9017          | 0.0971      | 0.2751       |
| `ext_radar`                     | ss_mcp_h3a            | 1     | cefr_A_edited | 0.5364        | 0.5364      | 0.5189  | 0.8851      | 0.9847          | 0.0143      | 0.2534       |
| `ext_radar`                     | ps_wcp_h3b            | 1     | cefr_A_edited | 0.4063        | 0.4063      | 0.4035  | 0.9295      | 0.9972          | 0.0022      | 0.1396       |
| `ext_radar`                     | ss_wcp_full           | 1     | cefr_A_edited | 0.4063        | 0.4063      | 0.4035  | 0.9295      | 0.9972          | 0.0022      | 0.1396       |
| `kev_fitted_clean_fit_s1337`    | global_split          | 1     | ellipse_ell   | 0.9497        | 0.6820      | 0.0000  | 0.1045      | 0.1079          | 0.7799      | 0.9510       |
| `kev_fitted_clean_fit_s1337`    | length_mcp_2505_05084 | len   | cefr_B_edited | 0.6900        | 0.5700      | 0.2612  | 0.4972      | 0.5505          | 0.3496      | 0.7885       |
| `kev_fitted_clean_fit_s1337`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9497        | 0.6820      | 0.0000  | 0.1045      | 0.1079          | 0.7799      | 0.9510       |
| `kev_fitted_clean_fit_s1337`    | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9178        | 0.7135      | 0.0000  | 0.1958      | 0.1333          | 0.7549      | 0.8995       |
| `kev_fitted_clean_fit_s1337`    | ss_wcp_full           | 1     | ellipse_ell   | 0.9178        | 0.7135      | 0.0000  | 0.1958      | 0.1333          | 0.7549      | 0.8995       |
| `kev_fitted_clean_fit_s2026`    | global_split          | 1     | ellipse_ell   | 0.9460        | 0.7020      | 0.0000  | 0.1180      | 0.0135          | 0.7779      | 0.9711       |
| `kev_fitted_clean_fit_s2026`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6896        | 0.5296      | 0.0796  | 0.3927      | 0.3246          | 0.4932      | 0.9250       |
| `kev_fitted_clean_fit_s2026`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9460        | 0.7020      | 0.0000  | 0.1180      | 0.0135          | 0.7779      | 0.9711       |
| `kev_fitted_clean_fit_s2026`    | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9405        | 0.6995      | 0.0000  | 0.1395      | 0.0115          | 0.7755      | 0.9571       |
| `kev_fitted_clean_fit_s2026`    | ss_wcp_full           | 1     | ellipse_ell   | 0.9405        | 0.6995      | 0.0000  | 0.1395      | 0.0115          | 0.7755      | 0.9571       |
| `kev_fitted_clean_fit_s42`      | global_split          | 1     | ellipse_ell   | 0.9315        | 0.6515      | 0.0253  | 0.1258      | 0.0626          | 0.7340      | 0.8761       |
| `kev_fitted_clean_fit_s42`      | length_mcp_2505_05084 | len   | cefr_B_edited | 0.6709        | 0.6109      | 0.3007  | 0.5027      | 0.5175          | 0.2990      | 0.7069       |
| `kev_fitted_clean_fit_s42`      | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9315        | 0.6515      | 0.0253  | 0.1258      | 0.0626          | 0.7340      | 0.8761       |
| `kev_fitted_clean_fit_s42`      | ps_wcp_h3b            | 1     | ellipse_ell   | 0.0611        | 0.0611      | 0.0148  | 0.9101      | 0.8037          | 0.0377      | 0.6549       |
| `kev_fitted_clean_fit_s42`      | ss_wcp_full           | 1     | ellipse_ell   | 0.0611        | 0.0611      | 0.0148  | 0.9101      | 0.8037          | 0.0377      | 0.6549       |
| `kev_fitted_para_aug_s1337`     | global_split          | 1     | ellipse_ell   | 0.3775        | 0.3175      | 0.0195  | 0.5720      | 0.5075          | 0.2902      | 0.8999       |
| `kev_fitted_para_aug_s1337`     | length_mcp_2505_05084 | len   | cefr_B_edited | 0.3727        | 0.3527      | 0.1482  | 0.6647      | 0.6460          | 0.1822      | 0.8377       |
| `kev_fitted_para_aug_s1337`     | ss_mcp_h3a            | 1     | ellipse_ell   | 0.3775        | 0.3175      | 0.0195  | 0.5720      | 0.5075          | 0.2902      | 0.8999       |
| `kev_fitted_para_aug_s1337`     | ps_wcp_h3b            | 1     | ellipse_ell   | 0.1520        | 0.1520      | 0.0200  | 0.8446      | 0.7477          | 0.1067      | 0.8056       |
| `kev_fitted_para_aug_s1337`     | ss_wcp_full           | 1     | ellipse_ell   | 0.1520        | 0.1520      | 0.0200  | 0.8446      | 0.7477          | 0.1067      | 0.8056       |
| `kev_fitted_para_aug_s2026`     | global_split          | 1     | ellipse_ell   | 0.8886        | 0.7210      | 0.0000  | 0.2203      | 0.0777          | 0.7275      | 0.9486       |
| `kev_fitted_para_aug_s2026`     | length_mcp_2505_05084 | len   | persuade_ell  | 0.6520        | 0.5320      | 0.0483  | 0.3977      | 0.3308          | 0.4877      | 0.9114       |
| `kev_fitted_para_aug_s2026`     | ss_mcp_h3a            | 1     | ellipse_ell   | 0.8886        | 0.7210      | 0.0000  | 0.2203      | 0.0777          | 0.7275      | 0.9486       |
| `kev_fitted_para_aug_s2026`     | ps_wcp_h3b            | 1     | ellipse_ell   | 0.4219        | 0.4548      | 0.0000  | 0.5527      | 0.4031          | 0.3989      | 0.9086       |
| `kev_fitted_para_aug_s2026`     | ss_wcp_full           | 1     | ellipse_ell   | 0.4219        | 0.4548      | 0.0000  | 0.5527      | 0.4031          | 0.3989      | 0.9086       |
| `kev_fitted_para_aug_s42`       | global_split          | 1     | ellipse_ell   | 0.8959        | 0.7047      | 0.0000  | 0.1459      | 0.0673          | 0.7314      | 0.9657       |
| `kev_fitted_para_aug_s42`       | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7299        | 0.5699      | 0.1389  | 0.3864      | 0.3401          | 0.4778      | 0.9209       |
| `kev_fitted_para_aug_s42`       | ss_mcp_h3a            | 1     | ellipse_ell   | 0.8959        | 0.7047      | 0.0000  | 0.1459      | 0.0673          | 0.7314      | 0.9657       |
| `kev_fitted_para_aug_s42`       | ps_wcp_h3b            | 1     | cefr_C_edited | 0.3688        | 0.3488      | 0.0053  | 0.6277      | 0.5026          | 0.2934      | 0.9367       |
| `kev_fitted_para_aug_s42`       | ss_wcp_full           | 1     | cefr_C_edited | 0.3688        | 0.3488      | 0.0053  | 0.6277      | 0.5026          | 0.2934      | 0.9367       |
| `mbert_large_clean_fit_s1337`   | global_split          | 1     | ellipse_ell   | 0.9445        | 0.5840      | 0.0000  | 0.0459      | 0.0079          | 0.7815      | 0.9838       |
| `mbert_large_clean_fit_s1337`   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6325        | 0.4725      | 0.2052  | 0.4572      | 0.4698          | 0.3460      | 0.8197       |
| `mbert_large_clean_fit_s1337`   | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9445        | 0.5840      | 0.0000  | 0.0459      | 0.0079          | 0.7815      | 0.9838       |
| `mbert_large_clean_fit_s1337`   | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9418        | 0.6438      | 0.0000  | 0.0818      | 0.0060          | 0.7807      | 0.9832       |
| `mbert_large_clean_fit_s1337`   | ss_wcp_full           | 1     | ellipse_ell   | 0.9418        | 0.6438      | 0.0000  | 0.0818      | 0.0060          | 0.7807      | 0.9832       |
| `mbert_large_clean_fit_s2026`   | global_split          | 1     | ellipse_ell   | 0.9480        | 0.6655      | 0.0000  | 0.0324      | 0.0040          | 0.7819      | 0.9906       |
| `mbert_large_clean_fit_s2026`   | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6558        | 0.4958      | 0.2101  | 0.4133      | 0.4416          | 0.3613      | 0.9100       |
| `mbert_large_clean_fit_s2026`   | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9480        | 0.6655      | 0.0000  | 0.0324      | 0.0040          | 0.7819      | 0.9906       |
| `mbert_large_clean_fit_s2026`   | ps_wcp_h3b            | 1     | ellipse_ell   | 0.9423        | 0.7445      | 0.0000  | 0.1094      | 0.0143          | 0.7797      | 0.9856       |
| `mbert_large_clean_fit_s2026`   | ss_wcp_full           | 1     | ellipse_ell   | 0.9423        | 0.7445      | 0.0000  | 0.1094      | 0.0143          | 0.7797      | 0.9856       |
| `mbert_large_clean_fit_s42`     | global_split          | 1     | ellipse_ell   | 0.9477        | 0.4255      | 0.0000  | 0.0031      | 0.0004          | 0.7847      | 0.9895       |
| `mbert_large_clean_fit_s42`     | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7104        | 0.4904      | 0.2724  | 0.3996      | 0.4460          | 0.3566      | 0.8995       |
| `mbert_large_clean_fit_s42`     | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9477        | 0.4255      | 0.0000  | 0.0031      | 0.0004          | 0.7847      | 0.9895       |
| `mbert_large_clean_fit_s42`     | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0571        | 0.0571      | 0.0454  | 0.8783      | 0.7813          | 0.0095      | 0.7559       |
| `mbert_large_clean_fit_s42`     | ss_wcp_full           | 1     | cefr_C_edited | 0.0571        | 0.0571      | 0.0454  | 0.8783      | 0.7813          | 0.0095      | 0.7559       |
| `mbert_large_para_aug_s1337`    | global_split          | 1     | ellipse_ell   | 0.9310        | 0.5310      | 0.0085  | 0.0713      | 0.0354          | 0.7481      | 0.9816       |
| `mbert_large_para_aug_s1337`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7039        | 0.5039      | 0.1446  | 0.3586      | 0.3494          | 0.4533      | 0.9194       |
| `mbert_large_para_aug_s1337`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9310        | 0.5310      | 0.0085  | 0.0713      | 0.0354          | 0.7481      | 0.9816       |
| `mbert_large_para_aug_s1337`    | ps_wcp_h3b            | 1     | cefr_C_edited | 0.1558        | 0.1558      | 0.1153  | 0.8893      | 0.7678          | 0.0330      | 0.9154       |
| `mbert_large_para_aug_s1337`    | ss_wcp_full           | 1     | cefr_C_edited | 0.1558        | 0.1558      | 0.1153  | 0.8893      | 0.7678          | 0.0330      | 0.9154       |
| `mbert_large_para_aug_s2026`    | global_split          | 1     | ellipse_ell   | 0.7393        | 0.5277      | 0.0000  | 0.1467      | 0.0993          | 0.6538      | 0.9751       |
| `mbert_large_para_aug_s2026`    | length_mcp_2505_05084 | len   | cefr_C_edited | 0.6117        | 0.4917      | 0.1262  | 0.3966      | 0.3921          | 0.3923      | 0.9221       |
| `mbert_large_para_aug_s2026`    | ss_mcp_h3a            | 1     | ellipse_ell   | 0.7393        | 0.5277      | 0.0000  | 0.1467      | 0.0993          | 0.6538      | 0.9751       |
| `mbert_large_para_aug_s2026`    | ps_wcp_h3b            | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1327  | 0.8444      | 0.7563          | 0.0324      | 0.9386       |
| `mbert_large_para_aug_s2026`    | ss_wcp_full           | 1     | cefr_C_edited | 0.1727        | 0.1727      | 0.1327  | 0.8444      | 0.7563          | 0.0324      | 0.9386       |
| `mbert_large_para_aug_s42`      | global_split          | 1     | ellipse_ell   | 0.9139        | 0.5334      | 0.0000  | 0.0657      | 0.0286          | 0.7549      | 0.9880       |
| `mbert_large_para_aug_s42`      | length_mcp_2505_05084 | len   | cefr_C_edited | 0.7104        | 0.4904      | 0.1486  | 0.3344      | 0.3393          | 0.4555      | 0.9335       |
| `mbert_large_para_aug_s42`      | ss_mcp_h3a            | 1     | ellipse_ell   | 0.9139        | 0.5334      | 0.0000  | 0.0657      | 0.0286          | 0.7549      | 0.9880       |
| `mbert_large_para_aug_s42`      | ps_wcp_h3b            | 1     | cefr_C_edited | 0.0987        | 0.0987      | 0.0512  | 0.8737      | 0.7660          | 0.0385      | 0.9254       |
| `mbert_large_para_aug_s42`      | ss_wcp_full           | 1     | cefr_C_edited | 0.0987        | 0.0987      | 0.0512  | 0.8737      | 0.7660          | 0.0385      | 0.9254       |
| `zs_surprisal`                  | global_split          | 1     | cefr_A_edited | 0.0671        | 0.0671      | 0.0656  | 0.9905      | 0.9944          | 0.0036      | 0.5119       |
| `zs_surprisal`                  | length_mcp_2505_05084 | len   | cefr_C_edited | 0.0143        | 0.0143      | 0.0113  | 0.9947      | 0.9913          | 0.0046      | 0.4790       |
| `zs_surprisal`                  | ss_mcp_h3a            | 1     | cefr_A_edited | 0.0671        | 0.0671      | 0.0656  | 0.9905      | 0.9944          | 0.0036      | 0.5119       |
| `zs_surprisal`                  | ps_wcp_h3b            | 1     | cefr_A_edited | 0.1070        | 0.1070      | 0.1012  | 0.9793      | 0.9863          | 0.0119      | 0.5903       |
| `zs_surprisal`                  | ss_wcp_full           | 1     | cefr_A_edited | 0.1070        | 0.1070      | 0.1012  | 0.9793      | 0.9863          | 0.0119      | 0.5903       |

## Native vs. ESL (Raw) vs. Human-Edited ESL FPR with 95pct Cluster-Bootstrap CIs

| Run ID                          | Method                | Cohort     | n     | FPR    | FPR_CI_lo | FPR_CI_hi | Abstain_Rate |
| ------------------------------- | --------------------- | ---------- | ----- | ------ | --------- | --------- | ------------ |
| `deberta_large_clean_fit_s1337` | raw_ts                | native     | 4050  | 0.1190 | 0.1094    | 0.1294    | 0.0000       |
| `deberta_large_clean_fit_s1337` | raw_ts                | esl_raw    | 10782 | 0.0283 | 0.0253    | 0.0313    | 0.0000       |
| `deberta_large_clean_fit_s1337` | raw_ts                | esl_edited | 3300  | 0.2218 | 0.2079    | 0.2364    | 0.0000       |
| `deberta_large_clean_fit_s1337` | global_split          | native     | 4050  | 0.1180 | 0.1079    | 0.1277    | 0.7736       |
| `deberta_large_clean_fit_s1337` | global_split          | esl_raw    | 10782 | 0.0545 | 0.0503    | 0.0587    | 0.6957       |
| `deberta_large_clean_fit_s1337` | global_split          | esl_edited | 3300  | 0.1585 | 0.1464    | 0.1709    | 0.7761       |
| `deberta_large_clean_fit_s1337` | length_mcp_2505_05084 | native     | 4050  | 0.0432 | 0.0368    | 0.0499    | 0.8825       |
| `deberta_large_clean_fit_s1337` | length_mcp_2505_05084 | esl_raw    | 10782 | 0.0183 | 0.0158    | 0.0208    | 0.7973       |
| `deberta_large_clean_fit_s1337` | length_mcp_2505_05084 | esl_edited | 3300  | 0.1012 | 0.0915    | 0.1115    | 0.8418       |
| `deberta_large_clean_fit_s1337` | ss_mcp_h3a            | native     | 4050  | 0.1180 | 0.1079    | 0.1277    | 0.7736       |
| `deberta_large_clean_fit_s1337` | ss_mcp_h3a            | esl_raw    | 10782 | 0.0545 | 0.0503    | 0.0587    | 0.6957       |
| `deberta_large_clean_fit_s1337` | ss_mcp_h3a            | esl_edited | 3300  | 0.1585 | 0.1464    | 0.1709    | 0.7761       |
| `deberta_large_clean_fit_s1337` | ps_wcp_h3b            | native     | 4050  | 0.0210 | 0.0168    | 0.0254    | 0.9627       |
| `deberta_large_clean_fit_s1337` | ps_wcp_h3b            | esl_raw    | 10782 | 0.0152 | 0.0130    | 0.0175    | 0.9715       |
| `deberta_large_clean_fit_s1337` | ps_wcp_h3b            | esl_edited | 3300  | 0.0485 | 0.0415    | 0.0558    | 0.9336       |
| `deberta_large_clean_fit_s1337` | ss_wcp_full           | native     | 4050  | 0.0210 | 0.0168    | 0.0254    | 0.9627       |
| `deberta_large_clean_fit_s1337` | ss_wcp_full           | esl_raw    | 10782 | 0.0152 | 0.0130    | 0.0175    | 0.9715       |
| `deberta_large_clean_fit_s1337` | ss_wcp_full           | esl_edited | 3300  | 0.0485 | 0.0415    | 0.0558    | 0.9336       |
| `deberta_large_clean_fit_s2026` | raw_ts                | native     | 4050  | 0.1331 | 0.1227    | 0.1437    | 0.0000       |
| `deberta_large_clean_fit_s2026` | raw_ts                | esl_raw    | 10782 | 0.0507 | 0.0466    | 0.0549    | 0.0000       |
| `deberta_large_clean_fit_s2026` | raw_ts                | esl_edited | 3300  | 0.4185 | 0.4018    | 0.4352    | 0.0000       |
| `deberta_large_clean_fit_s2026` | global_split          | native     | 4050  | 0.1326 | 0.1220    | 0.1432    | 0.7402       |
| `deberta_large_clean_fit_s2026` | global_split          | esl_raw    | 10782 | 0.0532 | 0.0493    | 0.0575    | 0.6746       |
| `deberta_large_clean_fit_s2026` | global_split          | esl_edited | 3300  | 0.1867 | 0.1736    | 0.1994    | 0.7870       |
| `deberta_large_clean_fit_s2026` | length_mcp_2505_05084 | native     | 4050  | 0.0454 | 0.0390    | 0.0521    | 0.8652       |
| `deberta_large_clean_fit_s2026` | length_mcp_2505_05084 | esl_raw    | 10782 | 0.0265 | 0.0236    | 0.0296    | 0.7749       |
| `deberta_large_clean_fit_s2026` | length_mcp_2505_05084 | esl_edited | 3300  | 0.1445 | 0.1333    | 0.1567    | 0.8291       |
| `deberta_large_clean_fit_s2026` | ss_mcp_h3a            | native     | 4050  | 0.1326 | 0.1220    | 0.1432    | 0.7402       |
| `deberta_large_clean_fit_s2026` | ss_mcp_h3a            | esl_raw    | 10782 | 0.0532 | 0.0493    | 0.0575    | 0.6746       |
| `deberta_large_clean_fit_s2026` | ss_mcp_h3a            | esl_edited | 3300  | 0.1867 | 0.1736    | 0.1994    | 0.7870       |
| `deberta_large_clean_fit_s2026` | ps_wcp_h3b            | native     | 4050  | 0.0044 | 0.0025    | 0.0067    | 0.9716       |
| `deberta_large_clean_fit_s2026` | ps_wcp_h3b            | esl_raw    | 10782 | 0.0029 | 0.0019    | 0.0039    | 0.9615       |
| `deberta_large_clean_fit_s2026` | ps_wcp_h3b            | esl_edited | 3300  | 0.0118 | 0.0085    | 0.0158    | 0.9779       |
| `deberta_large_clean_fit_s2026` | ss_wcp_full           | native     | 4050  | 0.0044 | 0.0025    | 0.0067    | 0.9716       |
| `deberta_large_clean_fit_s2026` | ss_wcp_full           | esl_raw    | 10782 | 0.0029 | 0.0019    | 0.0039    | 0.9615       |
| `deberta_large_clean_fit_s2026` | ss_wcp_full           | esl_edited | 3300  | 0.0118 | 0.0085    | 0.0158    | 0.9779       |
| `deberta_large_clean_fit_s42`   | raw_ts                | native     | 4050  | 0.0501 | 0.0437    | 0.0570    | 0.0000       |
| `deberta_large_clean_fit_s42`   | raw_ts                | esl_raw    | 10782 | 0.0039 | 0.0028    | 0.0051    | 0.0000       |
| `deberta_large_clean_fit_s42`   | raw_ts                | esl_edited | 3300  | 0.0779 | 0.0688    | 0.0873    | 0.0000       |
| `deberta_large_clean_fit_s42`   | global_split          | native     | 4050  | 0.0536 | 0.0467    | 0.0605    | 0.3857       |
| `deberta_large_clean_fit_s42`   | global_split          | esl_raw    | 10782 | 0.0052 | 0.0039    | 0.0066    | 0.2066       |
| `deberta_large_clean_fit_s42`   | global_split          | esl_edited | 3300  | 0.0788 | 0.0697    | 0.0879    | 0.8358       |
| `deberta_large_clean_fit_s42`   | length_mcp_2505_05084 | native     | 4050  | 0.0096 | 0.0067    | 0.0128    | 0.5731       |
| `deberta_large_clean_fit_s42`   | length_mcp_2505_05084 | esl_raw    | 10782 | 0.0026 | 0.0017    | 0.0035    | 0.4493       |
| `deberta_large_clean_fit_s42`   | length_mcp_2505_05084 | esl_edited | 3300  | 0.0621 | 0.0539    | 0.0706    | 0.8748       |
| `deberta_large_clean_fit_s42`   | ss_mcp_h3a            | native     | 4050  | 0.0536 | 0.0467    | 0.0605    | 0.3857       |
| `deberta_large_clean_fit_s42`   | ss_mcp_h3a            | esl_raw    | 10782 | 0.0052 | 0.0039    | 0.0066    | 0.2066       |
| `deberta_large_clean_fit_s42`   | ss_mcp_h3a            | esl_edited | 3300  | 0.0788 | 0.0697    | 0.0879    | 0.8358       |
| `deberta_large_clean_fit_s42`   | ps_wcp_h3b            | native     | 4050  | 0.0657 | 0.0580    | 0.0731    | 0.7763       |
| `deberta_large_clean_fit_s42`   | ps_wcp_h3b            | esl_raw    | 10782 | 0.0070 | 0.0054    | 0.0085    | 0.6385       |
| `deberta_large_clean_fit_s42`   | ps_wcp_h3b            | esl_edited | 3300  | 0.1158 | 0.1048    | 0.1267    | 0.8794       |
| `deberta_large_clean_fit_s42`   | ss_wcp_full           | native     | 4050  | 0.0657 | 0.0580    | 0.0731    | 0.7763       |
| `deberta_large_clean_fit_s42`   | ss_wcp_full           | esl_raw    | 10782 | 0.0070 | 0.0054    | 0.0085    | 0.6385       |
| `deberta_large_clean_fit_s42`   | ss_wcp_full           | esl_edited | 3300  | 0.1158 | 0.1048    | 0.1267    | 0.8794       |
| `deberta_large_para_aug_s42`    | raw_ts                | native     | 4050  | 0.2526 | 0.2388    | 0.2657    | 0.0000       |
| `deberta_large_para_aug_s42`    | raw_ts                | esl_raw    | 10782 | 0.0849 | 0.0795    | 0.0903    | 0.0000       |
| `deberta_large_para_aug_s42`    | raw_ts                | esl_edited | 3300  | 0.2733 | 0.2582    | 0.2885    | 0.0000       |
| `deberta_large_para_aug_s42`    | global_split          | native     | 4050  | 0.2573 | 0.2440    | 0.2709    | 0.6227       |
| `deberta_large_para_aug_s42`    | global_split          | esl_raw    | 10782 | 0.0918 | 0.0862    | 0.0975    | 0.7443       |
| `deberta_large_para_aug_s42`    | global_split          | esl_edited | 3300  | 0.2712 | 0.2561    | 0.2864    | 0.6855       |
| `deberta_large_para_aug_s42`    | length_mcp_2505_05084 | native     | 4050  | 0.1390 | 0.1281    | 0.1496    | 0.7635       |
| `deberta_large_para_aug_s42`    | length_mcp_2505_05084 | esl_raw    | 10782 | 0.0695 | 0.0646    | 0.0741    | 0.7939       |
| `deberta_large_para_aug_s42`    | length_mcp_2505_05084 | esl_edited | 3300  | 0.1997 | 0.1867    | 0.2136    | 0.7615       |
| `deberta_large_para_aug_s42`    | ss_mcp_h3a            | native     | 4050  | 0.2573 | 0.2440    | 0.2709    | 0.6227       |
| `deberta_large_para_aug_s42`    | ss_mcp_h3a            | esl_raw    | 10782 | 0.0918 | 0.0862    | 0.0975    | 0.7443       |
| `deberta_large_para_aug_s42`    | ss_mcp_h3a            | esl_edited | 3300  | 0.2712 | 0.2561    | 0.2864    | 0.6855       |
| `deberta_large_para_aug_s42`    | ps_wcp_h3b            | native     | 4050  | 0.1723 | 0.1602    | 0.1837    | 0.7640       |
| `deberta_large_para_aug_s42`    | ps_wcp_h3b            | esl_raw    | 10782 | 0.0478 | 0.0436    | 0.0518    | 0.8851       |
| `deberta_large_para_aug_s42`    | ps_wcp_h3b            | esl_edited | 3300  | 0.1673 | 0.1552    | 0.1806    | 0.8015       |
| `deberta_large_para_aug_s42`    | ss_wcp_full           | native     | 4050  | 0.1723 | 0.1602    | 0.1837    | 0.7640       |
| `deberta_large_para_aug_s42`    | ss_wcp_full           | esl_raw    | 10782 | 0.0478 | 0.0436    | 0.0518    | 0.8851       |
| `deberta_large_para_aug_s42`    | ss_wcp_full           | esl_edited | 3300  | 0.1673 | 0.1552    | 0.1806    | 0.8015       |
| `ext_desklib`                   | raw_ts                | native     | 4050  | 0.0128 | 0.0094    | 0.0163    | 0.0000       |
| `ext_desklib`                   | raw_ts                | esl_raw    | 10782 | 0.0299 | 0.0267    | 0.0330    | 0.0000       |
| `ext_desklib`                   | raw_ts                | esl_edited | 3300  | 0.2721 | 0.2579    | 0.2876    | 0.0000       |
| `ext_desklib`                   | global_split          | native     | 4050  | 0.0094 | 0.0064    | 0.0123    | 0.4343       |
| `ext_desklib`                   | global_split          | esl_raw    | 10782 | 0.0249 | 0.0221    | 0.0279    | 0.4483       |
| `ext_desklib`                   | global_split          | esl_edited | 3300  | 0.2558 | 0.2421    | 0.2706    | 0.6591       |
| `ext_desklib`                   | length_mcp_2505_05084 | native     | 4050  | 0.0096 | 0.0067    | 0.0128    | 0.6951       |
| `ext_desklib`                   | length_mcp_2505_05084 | esl_raw    | 10782 | 0.0176 | 0.0152    | 0.0203    | 0.6893       |
| `ext_desklib`                   | length_mcp_2505_05084 | esl_edited | 3300  | 0.1648 | 0.1524    | 0.1779    | 0.7770       |
| `ext_desklib`                   | ss_mcp_h3a            | native     | 4050  | 0.0094 | 0.0064    | 0.0123    | 0.4343       |
| `ext_desklib`                   | ss_mcp_h3a            | esl_raw    | 10782 | 0.0249 | 0.0221    | 0.0279    | 0.4483       |
| `ext_desklib`                   | ss_mcp_h3a            | esl_edited | 3300  | 0.2558 | 0.2421    | 0.2706    | 0.6591       |
| `ext_desklib`                   | ps_wcp_h3b            | native     | 4050  | 0.0277 | 0.0227    | 0.0326    | 0.7128       |
| `ext_desklib`                   | ps_wcp_h3b            | esl_raw    | 10782 | 0.0517 | 0.0478    | 0.0560    | 0.7034       |
| `ext_desklib`                   | ps_wcp_h3b            | esl_edited | 3300  | 0.3815 | 0.3648    | 0.3979    | 0.5873       |
| `ext_desklib`                   | ss_wcp_full           | native     | 4050  | 0.0277 | 0.0227    | 0.0326    | 0.7128       |
| `ext_desklib`                   | ss_wcp_full           | esl_raw    | 10782 | 0.0517 | 0.0478    | 0.0560    | 0.7034       |
| `ext_desklib`                   | ss_wcp_full           | esl_edited | 3300  | 0.3815 | 0.3648    | 0.3979    | 0.5873       |
| `ext_radar`                     | raw_ts                | native     | 4050  | 0.0237 | 0.0190    | 0.0286    | 0.0000       |
| `ext_radar`                     | raw_ts                | esl_raw    | 10782 | 0.1058 | 0.1000    | 0.1118    | 0.0000       |
| `ext_radar`                     | raw_ts                | esl_edited | 3300  | 0.3270 | 0.3121    | 0.3418    | 0.0000       |
| `ext_radar`                     | global_split          | native     | 4050  | 0.0173 | 0.0136    | 0.0217    | 0.9820       |
| `ext_radar`                     | global_split          | esl_raw    | 10782 | 0.0937 | 0.0884    | 0.0991    | 0.9060       |
| `ext_radar`                     | global_split          | esl_edited | 3300  | 0.3018 | 0.2864    | 0.3167    | 0.6979       |
| `ext_radar`                     | length_mcp_2505_05084 | native     | 4050  | 0.1163 | 0.1064    | 0.1264    | 0.8832       |
| `ext_radar`                     | length_mcp_2505_05084 | esl_raw    | 10782 | 0.1298 | 0.1237    | 0.1362    | 0.8699       |
| `ext_radar`                     | length_mcp_2505_05084 | esl_edited | 3300  | 0.2179 | 0.2042    | 0.2327    | 0.7818       |
| `ext_radar`                     | ss_mcp_h3a            | native     | 4050  | 0.0173 | 0.0136    | 0.0217    | 0.9820       |
| `ext_radar`                     | ss_mcp_h3a            | esl_raw    | 10782 | 0.0937 | 0.0884    | 0.0991    | 0.9060       |
| `ext_radar`                     | ss_mcp_h3a            | esl_edited | 3300  | 0.3018 | 0.2864    | 0.3167    | 0.6979       |
| `ext_radar`                     | ps_wcp_h3b            | native     | 4050  | 0.0027 | 0.0012    | 0.0044    | 0.9968       |
| `ext_radar`                     | ps_wcp_h3b            | esl_raw    | 10782 | 0.0548 | 0.0505    | 0.0594    | 0.9449       |
| `ext_radar`                     | ps_wcp_h3b            | esl_edited | 3300  | 0.2033 | 0.1900    | 0.2167    | 0.7964       |
| `ext_radar`                     | ss_wcp_full           | native     | 4050  | 0.0027 | 0.0012    | 0.0044    | 0.9968       |
| `ext_radar`                     | ss_wcp_full           | esl_raw    | 10782 | 0.0548 | 0.0505    | 0.0594    | 0.9449       |
| `ext_radar`                     | ss_wcp_full           | esl_edited | 3300  | 0.2033 | 0.1900    | 0.2167    | 0.7964       |
| `kev_fitted_clean_fit_s1337`    | raw_ts                | native     | 4050  | 0.9521 | 0.9454    | 0.9588    | 0.0000       |
| `kev_fitted_clean_fit_s1337`    | raw_ts                | esl_raw    | 10782 | 0.8603 | 0.8536    | 0.8668    | 0.0000       |
| `kev_fitted_clean_fit_s1337`    | raw_ts                | esl_edited | 3300  | 0.7339 | 0.7188    | 0.7491    | 0.0000       |
| `kev_fitted_clean_fit_s1337`    | global_split          | native     | 4050  | 0.9536 | 0.9469    | 0.9600    | 0.0299       |
| `kev_fitted_clean_fit_s1337`    | global_split          | esl_raw    | 10782 | 0.8621 | 0.8553    | 0.8685    | 0.1020       |
| `kev_fitted_clean_fit_s1337`    | global_split          | esl_edited | 3300  | 0.7373 | 0.7224    | 0.7524    | 0.2042       |
| `kev_fitted_clean_fit_s1337`    | length_mcp_2505_05084 | native     | 4050  | 0.4249 | 0.4099    | 0.4405    | 0.5607       |
| `kev_fitted_clean_fit_s1337`    | length_mcp_2505_05084 | esl_raw    | 10782 | 0.4597 | 0.4502    | 0.4686    | 0.5113       |
| `kev_fitted_clean_fit_s1337`    | length_mcp_2505_05084 | esl_edited | 3300  | 0.5870 | 0.5700    | 0.6033    | 0.3733       |
| `kev_fitted_clean_fit_s1337`    | ss_mcp_h3a            | native     | 4050  | 0.9536 | 0.9469    | 0.9600    | 0.0299       |
| `kev_fitted_clean_fit_s1337`    | ss_mcp_h3a            | esl_raw    | 10782 | 0.8621 | 0.8553    | 0.8685    | 0.1020       |
| `kev_fitted_clean_fit_s1337`    | ss_mcp_h3a            | esl_edited | 3300  | 0.7373 | 0.7224    | 0.7524    | 0.2042       |
| `kev_fitted_clean_fit_s1337`    | ps_wcp_h3b            | native     | 4050  | 0.9247 | 0.9163    | 0.9328    | 0.0593       |
| `kev_fitted_clean_fit_s1337`    | ps_wcp_h3b            | esl_raw    | 10782 | 0.7822 | 0.7743    | 0.7902    | 0.1857       |
| `kev_fitted_clean_fit_s1337`    | ps_wcp_h3b            | esl_edited | 3300  | 0.5500 | 0.5327    | 0.5667    | 0.3967       |
| `kev_fitted_clean_fit_s1337`    | ss_wcp_full           | native     | 4050  | 0.9247 | 0.9163    | 0.9328    | 0.0593       |
| `kev_fitted_clean_fit_s1337`    | ss_wcp_full           | esl_raw    | 10782 | 0.7822 | 0.7743    | 0.7902    | 0.1857       |
| `kev_fitted_clean_fit_s1337`    | ss_wcp_full           | esl_edited | 3300  | 0.5500 | 0.5327    | 0.5667    | 0.3967       |
| `kev_fitted_clean_fit_s2026`    | raw_ts                | native     | 4050  | 0.9531 | 0.9464    | 0.9595    | 0.0000       |
| `kev_fitted_clean_fit_s2026`    | raw_ts                | esl_raw    | 10782 | 0.8135 | 0.8063    | 0.8210    | 0.0000       |
| `kev_fitted_clean_fit_s2026`    | raw_ts                | esl_edited | 3300  | 0.6536 | 0.6370    | 0.6703    | 0.0000       |
| `kev_fitted_clean_fit_s2026`    | global_split          | native     | 4050  | 0.9533 | 0.9469    | 0.9598    | 0.0156       |
| `kev_fitted_clean_fit_s2026`    | global_split          | esl_raw    | 10782 | 0.8124 | 0.8050    | 0.8201    | 0.1126       |
| `kev_fitted_clean_fit_s2026`    | global_split          | esl_edited | 3300  | 0.6494 | 0.6330    | 0.6661    | 0.2615       |
| `kev_fitted_clean_fit_s2026`    | length_mcp_2505_05084 | native     | 4050  | 0.6044 | 0.5901    | 0.6200    | 0.3775       |
| `kev_fitted_clean_fit_s2026`    | length_mcp_2505_05084 | esl_raw    | 10782 | 0.5420 | 0.5324    | 0.5512    | 0.3986       |
| `kev_fitted_clean_fit_s2026`    | length_mcp_2505_05084 | esl_edited | 3300  | 0.5336 | 0.5164    | 0.5506    | 0.3921       |
| `kev_fitted_clean_fit_s2026`    | ss_mcp_h3a            | native     | 4050  | 0.9533 | 0.9469    | 0.9598    | 0.0156       |
| `kev_fitted_clean_fit_s2026`    | ss_mcp_h3a            | esl_raw    | 10782 | 0.8124 | 0.8050    | 0.8201    | 0.1126       |
| `kev_fitted_clean_fit_s2026`    | ss_mcp_h3a            | esl_edited | 3300  | 0.6494 | 0.6330    | 0.6661    | 0.2615       |
| `kev_fitted_clean_fit_s2026`    | ps_wcp_h3b            | native     | 4050  | 0.9509 | 0.9442    | 0.9573    | 0.0133       |
| `kev_fitted_clean_fit_s2026`    | ps_wcp_h3b            | esl_raw    | 10782 | 0.7807 | 0.7727    | 0.7890    | 0.1201       |
| `kev_fitted_clean_fit_s2026`    | ps_wcp_h3b            | esl_edited | 3300  | 0.5100 | 0.4921    | 0.5276    | 0.3579       |
| `kev_fitted_clean_fit_s2026`    | ss_wcp_full           | native     | 4050  | 0.9509 | 0.9442    | 0.9573    | 0.0133       |
| `kev_fitted_clean_fit_s2026`    | ss_wcp_full           | esl_raw    | 10782 | 0.7807 | 0.7727    | 0.7890    | 0.1201       |
| `kev_fitted_clean_fit_s2026`    | ss_wcp_full           | esl_edited | 3300  | 0.5100 | 0.4921    | 0.5276    | 0.3579       |
| `kev_fitted_clean_fit_s42`      | raw_ts                | native     | 4050  | 0.9563 | 0.9501    | 0.9627    | 0.0000       |
| `kev_fitted_clean_fit_s42`      | raw_ts                | esl_raw    | 10782 | 0.8472 | 0.8403    | 0.8542    | 0.0000       |
| `kev_fitted_clean_fit_s42`      | raw_ts                | esl_edited | 3300  | 0.7494 | 0.7342    | 0.7642    | 0.0000       |
| `kev_fitted_clean_fit_s42`      | global_split          | native     | 4050  | 0.8985 | 0.8891    | 0.9079    | 0.0654       |
| `kev_fitted_clean_fit_s42`      | global_split          | esl_raw    | 10782 | 0.7938 | 0.7862    | 0.8012    | 0.1151       |
| `kev_fitted_clean_fit_s42`      | global_split          | esl_edited | 3300  | 0.6691 | 0.6533    | 0.6861    | 0.2348       |
| `kev_fitted_clean_fit_s42`      | length_mcp_2505_05084 | native     | 4050  | 0.3664 | 0.3519    | 0.3810    | 0.5993       |
| `kev_fitted_clean_fit_s42`      | length_mcp_2505_05084 | esl_raw    | 10782 | 0.4058 | 0.3963    | 0.4150    | 0.5151       |
| `kev_fitted_clean_fit_s42`      | length_mcp_2505_05084 | esl_edited | 3300  | 0.5667 | 0.5497    | 0.5839    | 0.3436       |
| `kev_fitted_clean_fit_s42`      | ss_mcp_h3a            | native     | 4050  | 0.8985 | 0.8891    | 0.9079    | 0.0654       |
| `kev_fitted_clean_fit_s42`      | ss_mcp_h3a            | esl_raw    | 10782 | 0.7938 | 0.7862    | 0.8012    | 0.1151       |
| `kev_fitted_clean_fit_s42`      | ss_mcp_h3a            | esl_edited | 3300  | 0.6691 | 0.6533    | 0.6861    | 0.2348       |
| `kev_fitted_clean_fit_s42`      | ps_wcp_h3b            | native     | 4050  | 0.0457 | 0.0393    | 0.0519    | 0.9277       |
| `kev_fitted_clean_fit_s42`      | ps_wcp_h3b            | esl_raw    | 10782 | 0.0453 | 0.0415    | 0.0492    | 0.9035       |
| `kev_fitted_clean_fit_s42`      | ps_wcp_h3b            | esl_edited | 3300  | 0.0512 | 0.0439    | 0.0588    | 0.9103       |
| `kev_fitted_clean_fit_s42`      | ss_wcp_full           | native     | 4050  | 0.0457 | 0.0393    | 0.0519    | 0.9277       |
| `kev_fitted_clean_fit_s42`      | ss_wcp_full           | esl_raw    | 10782 | 0.0453 | 0.0415    | 0.0492    | 0.9035       |
| `kev_fitted_clean_fit_s42`      | ss_wcp_full           | esl_edited | 3300  | 0.0512 | 0.0439    | 0.0588    | 0.9103       |
| `kev_fitted_para_aug_s1337`     | raw_ts                | native     | 4050  | 0.3338 | 0.3195    | 0.3486    | 0.0000       |
| `kev_fitted_para_aug_s1337`     | raw_ts                | esl_raw    | 10782 | 0.3090 | 0.2999    | 0.3179    | 0.0000       |
| `kev_fitted_para_aug_s1337`     | raw_ts                | esl_edited | 3300  | 0.3033 | 0.2870    | 0.3191    | 0.0000       |
| `kev_fitted_para_aug_s1337`     | global_split          | native     | 4050  | 0.3543 | 0.3393    | 0.3691    | 0.5941       |
| `kev_fitted_para_aug_s1337`     | global_split          | esl_raw    | 10782 | 0.3325 | 0.3239    | 0.3412    | 0.5735       |
| `kev_fitted_para_aug_s1337`     | global_split          | esl_edited | 3300  | 0.3188 | 0.3030    | 0.3346    | 0.5397       |
| `kev_fitted_para_aug_s1337`     | length_mcp_2505_05084 | native     | 4050  | 0.2220 | 0.2096    | 0.2346    | 0.7452       |
| `kev_fitted_para_aug_s1337`     | length_mcp_2505_05084 | esl_raw    | 10782 | 0.2495 | 0.2414    | 0.2572    | 0.6697       |
| `kev_fitted_para_aug_s1337`     | length_mcp_2505_05084 | esl_edited | 3300  | 0.3133 | 0.2970    | 0.3294    | 0.5494       |
| `kev_fitted_para_aug_s1337`     | ss_mcp_h3a            | native     | 4050  | 0.3543 | 0.3393    | 0.3691    | 0.5941       |
| `kev_fitted_para_aug_s1337`     | ss_mcp_h3a            | esl_raw    | 10782 | 0.3325 | 0.3239    | 0.3412    | 0.5735       |
| `kev_fitted_para_aug_s1337`     | ss_mcp_h3a            | esl_edited | 3300  | 0.3188 | 0.3030    | 0.3346    | 0.5397       |
| `kev_fitted_para_aug_s1337`     | ps_wcp_h3b            | native     | 4050  | 0.1304 | 0.1198    | 0.1405    | 0.8593       |
| `kev_fitted_para_aug_s1337`     | ps_wcp_h3b            | esl_raw    | 10782 | 0.1276 | 0.1212    | 0.1339    | 0.8489       |
| `kev_fitted_para_aug_s1337`     | ps_wcp_h3b            | esl_edited | 3300  | 0.1379 | 0.1261    | 0.1497    | 0.8127       |
| `kev_fitted_para_aug_s1337`     | ss_wcp_full           | native     | 4050  | 0.1304 | 0.1198    | 0.1405    | 0.8593       |
| `kev_fitted_para_aug_s1337`     | ss_wcp_full           | esl_raw    | 10782 | 0.1276 | 0.1212    | 0.1339    | 0.8489       |
| `kev_fitted_para_aug_s1337`     | ss_wcp_full           | esl_edited | 3300  | 0.1379 | 0.1261    | 0.1497    | 0.8127       |
| `kev_fitted_para_aug_s2026`     | raw_ts                | native     | 4050  | 0.8904 | 0.8807    | 0.9000    | 0.0000       |
| `kev_fitted_para_aug_s2026`     | raw_ts                | esl_raw    | 10782 | 0.7220 | 0.7137    | 0.7306    | 0.0000       |
| `kev_fitted_para_aug_s2026`     | raw_ts                | esl_edited | 3300  | 0.4439 | 0.4261    | 0.4615    | 0.0000       |
| `kev_fitted_para_aug_s2026`     | global_split          | native     | 4050  | 0.8921 | 0.8825    | 0.9012    | 0.0904       |
| `kev_fitted_para_aug_s2026`     | global_split          | esl_raw    | 10782 | 0.7254 | 0.7169    | 0.7338    | 0.2089       |
| `kev_fitted_para_aug_s2026`     | global_split          | esl_edited | 3300  | 0.4479 | 0.4297    | 0.4652    | 0.4173       |
| `kev_fitted_para_aug_s2026`     | length_mcp_2505_05084 | native     | 4050  | 0.5978 | 0.5830    | 0.6136    | 0.3877       |
| `kev_fitted_para_aug_s2026`     | length_mcp_2505_05084 | esl_raw    | 10782 | 0.5032 | 0.4937    | 0.5128    | 0.3987       |
| `kev_fitted_para_aug_s2026`     | length_mcp_2505_05084 | esl_edited | 3300  | 0.3815 | 0.3642    | 0.3982    | 0.4070       |
| `kev_fitted_para_aug_s2026`     | ss_mcp_h3a            | native     | 4050  | 0.8921 | 0.8825    | 0.9012    | 0.0904       |
| `kev_fitted_para_aug_s2026`     | ss_mcp_h3a            | esl_raw    | 10782 | 0.7254 | 0.7169    | 0.7338    | 0.2089       |
| `kev_fitted_para_aug_s2026`     | ss_mcp_h3a            | esl_edited | 3300  | 0.4479 | 0.4297    | 0.4652    | 0.4173       |
| `kev_fitted_para_aug_s2026`     | ps_wcp_h3b            | native     | 4050  | 0.4891 | 0.4743    | 0.5040    | 0.4911       |
| `kev_fitted_para_aug_s2026`     | ps_wcp_h3b            | esl_raw    | 10782 | 0.3581 | 0.3494    | 0.3670    | 0.5722       |
| `kev_fitted_para_aug_s2026`     | ps_wcp_h3b            | esl_edited | 3300  | 0.2900 | 0.2748    | 0.3061    | 0.5645       |
| `kev_fitted_para_aug_s2026`     | ss_wcp_full           | native     | 4050  | 0.4891 | 0.4743    | 0.5040    | 0.4911       |
| `kev_fitted_para_aug_s2026`     | ss_wcp_full           | esl_raw    | 10782 | 0.3581 | 0.3494    | 0.3670    | 0.5722       |
| `kev_fitted_para_aug_s2026`     | ss_wcp_full           | esl_edited | 3300  | 0.2900 | 0.2748    | 0.3061    | 0.5645       |
| `kev_fitted_para_aug_s42`       | raw_ts                | native     | 4050  | 0.8983 | 0.8889    | 0.9074    | 0.0000       |
| `kev_fitted_para_aug_s42`       | raw_ts                | esl_raw    | 10782 | 0.7912 | 0.7835    | 0.7991    | 0.0000       |
| `kev_fitted_para_aug_s42`       | raw_ts                | esl_edited | 3300  | 0.6894 | 0.6736    | 0.7042    | 0.0000       |
| `kev_fitted_para_aug_s42`       | global_split          | native     | 4050  | 0.8960 | 0.8867    | 0.9052    | 0.0778       |
| `kev_fitted_para_aug_s42`       | global_split          | esl_raw    | 10782 | 0.7892 | 0.7815    | 0.7972    | 0.1456       |
| `kev_fitted_para_aug_s42`       | global_split          | esl_edited | 3300  | 0.6842 | 0.6682    | 0.6994    | 0.2306       |
| `kev_fitted_para_aug_s42`       | length_mcp_2505_05084 | native     | 4050  | 0.5857 | 0.5706    | 0.6010    | 0.3946       |
| `kev_fitted_para_aug_s42`       | length_mcp_2505_05084 | esl_raw    | 10782 | 0.5439 | 0.5344    | 0.5535    | 0.3996       |
| `kev_fitted_para_aug_s42`       | length_mcp_2505_05084 | esl_edited | 3300  | 0.5864 | 0.5691    | 0.6024    | 0.3333       |
| `kev_fitted_para_aug_s42`       | ss_mcp_h3a            | native     | 4050  | 0.8960 | 0.8867    | 0.9052    | 0.0778       |
| `kev_fitted_para_aug_s42`       | ss_mcp_h3a            | esl_raw    | 10782 | 0.7892 | 0.7815    | 0.7972    | 0.1456       |
| `kev_fitted_para_aug_s42`       | ss_mcp_h3a            | esl_edited | 3300  | 0.6842 | 0.6682    | 0.6994    | 0.2306       |
| `kev_fitted_para_aug_s42`       | ps_wcp_h3b            | native     | 4050  | 0.3593 | 0.3449    | 0.3743    | 0.6128       |
| `kev_fitted_para_aug_s42`       | ps_wcp_h3b            | esl_raw    | 10782 | 0.2996 | 0.2909    | 0.3084    | 0.6334       |
| `kev_fitted_para_aug_s42`       | ps_wcp_h3b            | esl_edited | 3300  | 0.2800 | 0.2648    | 0.2958    | 0.6276       |
| `kev_fitted_para_aug_s42`       | ss_wcp_full           | native     | 4050  | 0.3593 | 0.3449    | 0.3743    | 0.6128       |
| `kev_fitted_para_aug_s42`       | ss_wcp_full           | esl_raw    | 10782 | 0.2996 | 0.2909    | 0.3084    | 0.6334       |
| `kev_fitted_para_aug_s42`       | ss_wcp_full           | esl_edited | 3300  | 0.2800 | 0.2648    | 0.2958    | 0.6276       |
| `mbert_large_clean_fit_s1337`   | raw_ts                | native     | 4050  | 0.9570 | 0.9509    | 0.9632    | 0.0000       |
| `mbert_large_clean_fit_s1337`   | raw_ts                | esl_raw    | 10782 | 0.8277 | 0.8208    | 0.8347    | 0.0000       |
| `mbert_large_clean_fit_s1337`   | raw_ts                | esl_edited | 3300  | 0.6882 | 0.6721    | 0.7036    | 0.0000       |
| `mbert_large_clean_fit_s1337`   | global_split          | native     | 4050  | 0.9568 | 0.9504    | 0.9630    | 0.0047       |
| `mbert_large_clean_fit_s1337`   | global_split          | esl_raw    | 10782 | 0.8267 | 0.8201    | 0.8337    | 0.0419       |
| `mbert_large_clean_fit_s1337`   | global_split          | esl_edited | 3300  | 0.6855 | 0.6694    | 0.7006    | 0.1097       |
| `mbert_large_clean_fit_s1337`   | length_mcp_2505_05084 | native     | 4050  | 0.4240 | 0.4084    | 0.4393    | 0.5422       |
| `mbert_large_clean_fit_s1337`   | length_mcp_2505_05084 | esl_raw    | 10782 | 0.4087 | 0.3998    | 0.4179    | 0.4690       |
| `mbert_large_clean_fit_s1337`   | length_mcp_2505_05084 | esl_edited | 3300  | 0.4921 | 0.4752    | 0.5088    | 0.3142       |
| `mbert_large_clean_fit_s1337`   | ss_mcp_h3a            | native     | 4050  | 0.9568 | 0.9504    | 0.9630    | 0.0047       |
| `mbert_large_clean_fit_s1337`   | ss_mcp_h3a            | esl_raw    | 10782 | 0.8267 | 0.8201    | 0.8337    | 0.0419       |
| `mbert_large_clean_fit_s1337`   | ss_mcp_h3a            | esl_edited | 3300  | 0.6855 | 0.6694    | 0.7006    | 0.1097       |
| `mbert_large_clean_fit_s1337`   | ps_wcp_h3b            | native     | 4050  | 0.9558 | 0.9494    | 0.9620    | 0.0074       |
| `mbert_large_clean_fit_s1337`   | ps_wcp_h3b            | esl_raw    | 10782 | 0.8099 | 0.8024    | 0.8172    | 0.0789       |
| `mbert_large_clean_fit_s1337`   | ps_wcp_h3b            | esl_edited | 3300  | 0.6442 | 0.6282    | 0.6600    | 0.1827       |
| `mbert_large_clean_fit_s1337`   | ss_wcp_full           | native     | 4050  | 0.9558 | 0.9494    | 0.9620    | 0.0074       |
| `mbert_large_clean_fit_s1337`   | ss_wcp_full           | esl_raw    | 10782 | 0.8099 | 0.8024    | 0.8172    | 0.0789       |
| `mbert_large_clean_fit_s1337`   | ss_wcp_full           | esl_edited | 3300  | 0.6442 | 0.6282    | 0.6600    | 0.1827       |
| `mbert_large_clean_fit_s2026`   | raw_ts                | native     | 4050  | 0.9573 | 0.9511    | 0.9632    | 0.0000       |
| `mbert_large_clean_fit_s2026`   | raw_ts                | esl_raw    | 10782 | 0.8289 | 0.8216    | 0.8360    | 0.0000       |
| `mbert_large_clean_fit_s2026`   | raw_ts                | esl_edited | 3300  | 0.6821 | 0.6664    | 0.6982    | 0.0000       |
| `mbert_large_clean_fit_s2026`   | global_split          | native     | 4050  | 0.9573 | 0.9511    | 0.9632    | 0.0035       |
| `mbert_large_clean_fit_s2026`   | global_split          | esl_raw    | 10782 | 0.8240 | 0.8166    | 0.8315    | 0.0287       |
| `mbert_large_clean_fit_s2026`   | global_split          | esl_edited | 3300  | 0.6694 | 0.6536    | 0.6855    | 0.0800       |
| `mbert_large_clean_fit_s2026`   | length_mcp_2505_05084 | native     | 4050  | 0.4422 | 0.4272    | 0.4583    | 0.5259       |
| `mbert_large_clean_fit_s2026`   | length_mcp_2505_05084 | esl_raw    | 10782 | 0.4394 | 0.4303    | 0.4486    | 0.4242       |
| `mbert_large_clean_fit_s2026`   | length_mcp_2505_05084 | esl_edited | 3300  | 0.5233 | 0.5064    | 0.5406    | 0.2394       |
| `mbert_large_clean_fit_s2026`   | ss_mcp_h3a            | native     | 4050  | 0.9573 | 0.9511    | 0.9632    | 0.0035       |
| `mbert_large_clean_fit_s2026`   | ss_mcp_h3a            | esl_raw    | 10782 | 0.8240 | 0.8166    | 0.8315    | 0.0287       |
| `mbert_large_clean_fit_s2026`   | ss_mcp_h3a            | esl_edited | 3300  | 0.6694 | 0.6536    | 0.6855    | 0.0800       |
| `mbert_large_clean_fit_s2026`   | ps_wcp_h3b            | native     | 4050  | 0.9553 | 0.9491    | 0.9615    | 0.0143       |
| `mbert_large_clean_fit_s2026`   | ps_wcp_h3b            | esl_raw    | 10782 | 0.7982 | 0.7909    | 0.8060    | 0.1025       |
| `mbert_large_clean_fit_s2026`   | ps_wcp_h3b            | esl_edited | 3300  | 0.5867 | 0.5703    | 0.6042    | 0.2488       |
| `mbert_large_clean_fit_s2026`   | ss_wcp_full           | native     | 4050  | 0.9553 | 0.9491    | 0.9615    | 0.0143       |
| `mbert_large_clean_fit_s2026`   | ss_wcp_full           | esl_raw    | 10782 | 0.7982 | 0.7909    | 0.8060    | 0.1025       |
| `mbert_large_clean_fit_s2026`   | ss_wcp_full           | esl_edited | 3300  | 0.5867 | 0.5703    | 0.6042    | 0.2488       |
| `mbert_large_clean_fit_s42`     | raw_ts                | native     | 4050  | 0.9605 | 0.9543    | 0.9662    | 0.0000       |
| `mbert_large_clean_fit_s42`     | raw_ts                | esl_raw    | 10782 | 0.8621 | 0.8558    | 0.8687    | 0.0000       |
| `mbert_large_clean_fit_s42`     | raw_ts                | esl_edited | 3300  | 0.7864 | 0.7724    | 0.8006    | 0.0000       |
| `mbert_large_clean_fit_s42`     | global_split          | native     | 4050  | 0.9602 | 0.9541    | 0.9659    | 0.0002       |
| `mbert_large_clean_fit_s42`     | global_split          | esl_raw    | 10782 | 0.8611 | 0.8548    | 0.8677    | 0.0037       |
| `mbert_large_clean_fit_s42`     | global_split          | esl_edited | 3300  | 0.7839 | 0.7697    | 0.7979    | 0.0045       |
| `mbert_large_clean_fit_s42`     | length_mcp_2505_05084 | native     | 4050  | 0.4353 | 0.4200    | 0.4501    | 0.5311       |
| `mbert_large_clean_fit_s42`     | length_mcp_2505_05084 | esl_raw    | 10782 | 0.4607 | 0.4518    | 0.4699    | 0.4168       |
| `mbert_large_clean_fit_s42`     | length_mcp_2505_05084 | esl_edited | 3300  | 0.6218 | 0.6052    | 0.6379    | 0.1818       |
| `mbert_large_clean_fit_s42`     | ss_mcp_h3a            | native     | 4050  | 0.9602 | 0.9541    | 0.9659    | 0.0002       |
| `mbert_large_clean_fit_s42`     | ss_mcp_h3a            | esl_raw    | 10782 | 0.8611 | 0.8548    | 0.8677    | 0.0037       |
| `mbert_large_clean_fit_s42`     | ss_mcp_h3a            | esl_edited | 3300  | 0.7839 | 0.7697    | 0.7979    | 0.0045       |
| `mbert_large_clean_fit_s42`     | ps_wcp_h3b            | native     | 4050  | 0.0116 | 0.0084    | 0.0148    | 0.9519       |
| `mbert_large_clean_fit_s42`     | ps_wcp_h3b            | esl_raw    | 10782 | 0.0055 | 0.0041    | 0.0069    | 0.8796       |
| `mbert_large_clean_fit_s42`     | ps_wcp_h3b            | esl_edited | 3300  | 0.0406 | 0.0339    | 0.0476    | 0.7839       |
| `mbert_large_clean_fit_s42`     | ss_wcp_full           | native     | 4050  | 0.0116 | 0.0084    | 0.0148    | 0.9519       |
| `mbert_large_clean_fit_s42`     | ss_wcp_full           | esl_raw    | 10782 | 0.0055 | 0.0041    | 0.0069    | 0.8796       |
| `mbert_large_clean_fit_s42`     | ss_wcp_full           | esl_edited | 3300  | 0.0406 | 0.0339    | 0.0476    | 0.7839       |
| `mbert_large_para_aug_s1337`    | raw_ts                | native     | 4050  | 0.9160 | 0.9074    | 0.9244    | 0.0000       |
| `mbert_large_para_aug_s1337`    | raw_ts                | esl_raw    | 10782 | 0.8236 | 0.8165    | 0.8309    | 0.0000       |
| `mbert_large_para_aug_s1337`    | raw_ts                | esl_edited | 3300  | 0.6573 | 0.6415    | 0.6736    | 0.0000       |
| `mbert_large_para_aug_s1337`    | global_split          | native     | 4050  | 0.9160 | 0.9074    | 0.9244    | 0.0422       |
| `mbert_large_para_aug_s1337`    | global_split          | esl_raw    | 10782 | 0.8232 | 0.8161    | 0.8306    | 0.0651       |
| `mbert_large_para_aug_s1337`    | global_split          | esl_edited | 3300  | 0.6561 | 0.6397    | 0.6721    | 0.1270       |
| `mbert_large_para_aug_s1337`    | length_mcp_2505_05084 | native     | 4050  | 0.5548 | 0.5402    | 0.5714    | 0.4123       |
| `mbert_large_para_aug_s1337`    | length_mcp_2505_05084 | esl_raw    | 10782 | 0.5344 | 0.5252    | 0.5437    | 0.3680       |
| `mbert_large_para_aug_s1337`    | length_mcp_2505_05084 | esl_edited | 3300  | 0.5415 | 0.5248    | 0.5582    | 0.2618       |
| `mbert_large_para_aug_s1337`    | ss_mcp_h3a            | native     | 4050  | 0.9160 | 0.9074    | 0.9244    | 0.0422       |
| `mbert_large_para_aug_s1337`    | ss_mcp_h3a            | esl_raw    | 10782 | 0.8232 | 0.8161    | 0.8306    | 0.0651       |
| `mbert_large_para_aug_s1337`    | ss_mcp_h3a            | esl_edited | 3300  | 0.6561 | 0.6397    | 0.6721    | 0.1270       |
| `mbert_large_para_aug_s1337`    | ps_wcp_h3b            | native     | 4050  | 0.0400 | 0.0341    | 0.0464    | 0.9368       |
| `mbert_large_para_aug_s1337`    | ps_wcp_h3b            | esl_raw    | 10782 | 0.0221 | 0.0194    | 0.0249    | 0.9099       |
| `mbert_large_para_aug_s1337`    | ps_wcp_h3b            | esl_edited | 3300  | 0.0924 | 0.0830    | 0.1024    | 0.7636       |
| `mbert_large_para_aug_s1337`    | ss_wcp_full           | native     | 4050  | 0.0400 | 0.0341    | 0.0464    | 0.9368       |
| `mbert_large_para_aug_s1337`    | ss_wcp_full           | esl_raw    | 10782 | 0.0221 | 0.0194    | 0.0249    | 0.9099       |
| `mbert_large_para_aug_s1337`    | ss_wcp_full           | esl_edited | 3300  | 0.0924 | 0.0830    | 0.1024    | 0.7636       |
| `mbert_large_para_aug_s2026`    | raw_ts                | native     | 4050  | 0.8015 | 0.7899    | 0.8138    | 0.0000       |
| `mbert_large_para_aug_s2026`    | raw_ts                | esl_raw    | 10782 | 0.6342 | 0.6250    | 0.6432    | 0.0000       |
| `mbert_large_para_aug_s2026`    | raw_ts                | esl_edited | 3300  | 0.5273 | 0.5112    | 0.5445    | 0.0000       |
| `mbert_large_para_aug_s2026`    | global_split          | native     | 4050  | 0.8012 | 0.7896    | 0.8136    | 0.1210       |
| `mbert_large_para_aug_s2026`    | global_split          | esl_raw    | 10782 | 0.6339 | 0.6246    | 0.6429    | 0.1604       |
| `mbert_large_para_aug_s2026`    | global_split          | esl_edited | 3300  | 0.5270 | 0.5109    | 0.5445    | 0.1336       |
| `mbert_large_para_aug_s2026`    | length_mcp_2505_05084 | native     | 4050  | 0.4810 | 0.4667    | 0.4973    | 0.4659       |
| `mbert_large_para_aug_s2026`    | length_mcp_2505_05084 | esl_raw    | 10782 | 0.3962 | 0.3874    | 0.4054    | 0.4229       |
| `mbert_large_para_aug_s2026`    | length_mcp_2505_05084 | esl_edited | 3300  | 0.4485 | 0.4318    | 0.4652    | 0.2255       |
| `mbert_large_para_aug_s2026`    | ss_mcp_h3a            | native     | 4050  | 0.8012 | 0.7896    | 0.8136    | 0.1210       |
| `mbert_large_para_aug_s2026`    | ss_mcp_h3a            | esl_raw    | 10782 | 0.6339 | 0.6246    | 0.6429    | 0.1604       |
| `mbert_large_para_aug_s2026`    | ss_mcp_h3a            | esl_edited | 3300  | 0.5270 | 0.5109    | 0.5445    | 0.1336       |
| `mbert_large_para_aug_s2026`    | ps_wcp_h3b            | native     | 4050  | 0.0395 | 0.0336    | 0.0459    | 0.9244       |
| `mbert_large_para_aug_s2026`    | ps_wcp_h3b            | esl_raw    | 10782 | 0.0174 | 0.0150    | 0.0198    | 0.8610       |
| `mbert_large_para_aug_s2026`    | ps_wcp_h3b            | esl_edited | 3300  | 0.0858 | 0.0764    | 0.0961    | 0.6918       |
| `mbert_large_para_aug_s2026`    | ss_wcp_full           | native     | 4050  | 0.0395 | 0.0336    | 0.0459    | 0.9244       |
| `mbert_large_para_aug_s2026`    | ss_wcp_full           | esl_raw    | 10782 | 0.0174 | 0.0150    | 0.0198    | 0.8610       |
| `mbert_large_para_aug_s2026`    | ss_wcp_full           | esl_edited | 3300  | 0.0858 | 0.0764    | 0.0961    | 0.6918       |
| `mbert_large_para_aug_s42`      | raw_ts                | native     | 4050  | 0.9247 | 0.9163    | 0.9331    | 0.0000       |
| `mbert_large_para_aug_s42`      | raw_ts                | esl_raw    | 10782 | 0.7950 | 0.7873    | 0.8026    | 0.0000       |
| `mbert_large_para_aug_s42`      | raw_ts                | esl_edited | 3300  | 0.6336 | 0.6176    | 0.6500    | 0.0000       |
| `mbert_large_para_aug_s42`      | global_split          | native     | 4050  | 0.9242 | 0.9160    | 0.9328    | 0.0319       |
| `mbert_large_para_aug_s42`      | global_split          | esl_raw    | 10782 | 0.7942 | 0.7863    | 0.8018    | 0.0643       |
| `mbert_large_para_aug_s42`      | global_split          | esl_edited | 3300  | 0.6312 | 0.6148    | 0.6473    | 0.1121       |
| `mbert_large_para_aug_s42`      | length_mcp_2505_05084 | native     | 4050  | 0.5575 | 0.5422    | 0.5743    | 0.3990       |
| `mbert_large_para_aug_s42`      | length_mcp_2505_05084 | esl_raw    | 10782 | 0.5074 | 0.4980    | 0.5167    | 0.3515       |
| `mbert_large_para_aug_s42`      | length_mcp_2505_05084 | esl_edited | 3300  | 0.5500 | 0.5330    | 0.5673    | 0.1991       |
| `mbert_large_para_aug_s42`      | ss_mcp_h3a            | native     | 4050  | 0.9242 | 0.9160    | 0.9328    | 0.0319       |
| `mbert_large_para_aug_s42`      | ss_mcp_h3a            | esl_raw    | 10782 | 0.7942 | 0.7863    | 0.8018    | 0.0643       |
| `mbert_large_para_aug_s42`      | ss_mcp_h3a            | esl_edited | 3300  | 0.6312 | 0.6148    | 0.6473    | 0.1121       |
| `mbert_large_para_aug_s42`      | ps_wcp_h3b            | native     | 4050  | 0.0469 | 0.0405    | 0.0531    | 0.9247       |
| `mbert_large_para_aug_s42`      | ps_wcp_h3b            | esl_raw    | 10782 | 0.0162 | 0.0138    | 0.0186    | 0.8851       |
| `mbert_large_para_aug_s42`      | ps_wcp_h3b            | esl_edited | 3300  | 0.0521 | 0.0448    | 0.0597    | 0.7739       |
| `mbert_large_para_aug_s42`      | ss_wcp_full           | native     | 4050  | 0.0469 | 0.0405    | 0.0531    | 0.9247       |
| `mbert_large_para_aug_s42`      | ss_wcp_full           | esl_raw    | 10782 | 0.0162 | 0.0138    | 0.0186    | 0.8851       |
| `mbert_large_para_aug_s42`      | ss_wcp_full           | esl_edited | 3300  | 0.0521 | 0.0448    | 0.0597    | 0.7739       |
| `zs_surprisal`                  | raw_ts                | native     | 4050  | 0.0012 | 0.0002    | 0.0025    | 0.0000       |
| `zs_surprisal`                  | raw_ts                | esl_raw    | 10782 | 0.0034 | 0.0024    | 0.0045    | 0.0000       |
| `zs_surprisal`                  | raw_ts                | esl_edited | 3300  | 0.0382 | 0.0318    | 0.0449    | 0.0000       |
| `zs_surprisal`                  | global_split          | native     | 4050  | 0.0015 | 0.0005    | 0.0027    | 0.9983       |
| `zs_surprisal`                  | global_split          | esl_raw    | 10782 | 0.0033 | 0.0023    | 0.0045    | 0.9964       |
| `zs_surprisal`                  | global_split          | esl_edited | 3300  | 0.0382 | 0.0318    | 0.0448    | 0.9615       |
| `zs_surprisal`                  | length_mcp_2505_05084 | native     | 4050  | 0.0030 | 0.0012    | 0.0047    | 0.9960       |
| `zs_surprisal`                  | length_mcp_2505_05084 | esl_raw    | 10782 | 0.0021 | 0.0013    | 0.0031    | 0.9964       |
| `zs_surprisal`                  | length_mcp_2505_05084 | esl_edited | 3300  | 0.0127 | 0.0091    | 0.0167    | 0.9873       |
| `zs_surprisal`                  | ss_mcp_h3a            | native     | 4050  | 0.0015 | 0.0005    | 0.0027    | 0.9983       |
| `zs_surprisal`                  | ss_mcp_h3a            | esl_raw    | 10782 | 0.0033 | 0.0023    | 0.0045    | 0.9964       |
| `zs_surprisal`                  | ss_mcp_h3a            | esl_edited | 3300  | 0.0382 | 0.0318    | 0.0448    | 0.9615       |
| `zs_surprisal`                  | ps_wcp_h3b            | native     | 4050  | 0.0057 | 0.0035    | 0.0081    | 0.9943       |
| `zs_surprisal`                  | ps_wcp_h3b            | esl_raw    | 10782 | 0.0095 | 0.0077    | 0.0113    | 0.9905       |
| `zs_surprisal`                  | ps_wcp_h3b            | esl_edited | 3300  | 0.0758 | 0.0670    | 0.0852    | 0.9239       |
| `zs_surprisal`                  | ss_wcp_full           | native     | 4050  | 0.0057 | 0.0035    | 0.0081    | 0.9943       |
| `zs_surprisal`                  | ss_wcp_full           | esl_raw    | 10782 | 0.0095 | 0.0077    | 0.0113    | 0.9905       |
| `zs_surprisal`                  | ss_wcp_full           | esl_edited | 3300  | 0.0758 | 0.0670    | 0.0852    | 0.9239       |
