# Training data

The original local file was named `ml_tutor_dataset.json`. Its README describes a custom collection of machine learning, deep learning and LLM tutoring examples. Inspection found 200 records, 200 distinct literal user questions and one system/user/assistant sequence per record. The original notebook loaded this JSON file directly for the recorded run. Its earlier inline examples do not establish the origin of the full collection.

The author, source texts, generation process, review process and license are undocumented. No redistribution permission has been established. The original records are excluded. Use a collection you are authorized to train on and keep it local.

## Input contract

Save a UTF-8 JSON array at `data/ml_tutor_dataset.json` or change `DATA_PATH` in the notebook. This invented example illustrates one record.

```json
[
  {
    "messages": [
      {"role": "system", "content": "Explain machine learning in plain language."},
      {"role": "user", "content": "What does a feature column represent?"},
      {"role": "assistant", "content": "It records one property of each example, such as a house's floor area."}
    ]
  }
]
```

Supply at least two records with nonempty string content. Use consistent tutor instructions and check for personal data and near-duplicates across splits. The notebook shuffles and reserves 10% for validation with seed 42. The historical split had 180 training and 20 validation records. The recorded formatted training lengths ranged from 54 to 100 tokens (mean 71.88). Longer replacements may be truncated at 128 tokens.

Document sources, usage rights, collection and review methods for any replacement. Changing the data changes the experiment. Git ignores files in this directory except this guide.
