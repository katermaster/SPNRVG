# Data manifests

The files in `manifests/` are source-video partitions recovered from the historical
project. Their union follows the supplied UCF-Crime archive's official train/test
lists; a category-stratified 10% validation split was created from official
training sources with seed 42. The released lists, rather than a newly shuffled
split, are authoritative for this implementation.

The `clips/` files retain the original 138 training and 25 validation selections,
timestamps, English captions, review method, and preview hashes. `verified=true`
means sampled-frame caption/usability review. `anomaly_present` is unannotated;
category names are inherited from source folders and are not temporal event labels.

Training covers 14 source categories. The reviewed validation subset covers 13
and contains no Abuse clips. This is distinct from the larger validation source
partition, which includes that category. Do not label a 13-category diagnostic
as a complete 14-category evaluation.

The 13 example prompts select one training-source caption for each reviewed
validation category. This makes the demonstration spectral command's category
support explicit; these are not historical independent-test prompts.

No UCF-Crime videos or annotations beyond source indices/reviewed metadata are
distributed here. Obtain the dataset under its original terms. With the default
configuration, a manifest path such as `UCF_Crimes/Videos/Arrest/...mp4` is
resolved under `data/`. Existing installations can set `paths.data_root` instead.
