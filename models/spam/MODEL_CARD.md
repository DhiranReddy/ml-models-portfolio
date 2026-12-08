# Model card: SMS spam filter

**Model:** TF-IDF on word 1-2-grams + character 3-5-grams, then logistic regression (`class_weight="balanced"`). Exported as `model.skops`.
**Data:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5,574 messages (13% spam). 403 exact duplicates were removed **before** splitting so copies can't leak into the test set.
**Split:** stratified 80/20 (4,135 train / 1,034 test), seed 42. 5-fold CV on the training set only.

## Results (held-out test, threshold 0.5, positive = spam)

| Metric | Value |
|---|---|
| ROC AUC | 0.996 (CV 0.993 ± 0.003) |
| Recall (spam caught) | 0.924 |
| Precision | 0.938 |
| Specificity (ham kept) | 0.991 |

Confusion matrix (rows true, cols predicted):

| | ham | spam |
|---|---|---|
| **ham** | 895 | 8 |
| **spam** | 10 | 121 |

## Limitations
- 8 of 903 real messages (0.9%) were flagged as spam. Reading them, at least two (a "Career Tel" contact-add notice and a bank security broadcast) look like mislabeled marketing, so some of these errors are label noise. The rest are short, chatty messages ("Are you free now? can i call now?"). A real filter would raise the threshold, because losing a genuine message is worse than letting spam through.
- Exact duplicates are removed, but near-duplicates (the same template with a different number) remain and still flatter the score a little.
- Messages are from ~2011 UK/Singapore. Modern spam (phishing links, delivery and crypto scams) looks different, so expect lower recall in practice.
- English only.
