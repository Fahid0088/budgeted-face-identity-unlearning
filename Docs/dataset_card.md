# CelebA dataset card

Updated 2026-10-19. The user manually downloaded the required files after receiving the exact official author-linked URLs. Both files were verified and images extracted locally.

## Source and access

[Official page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html); [official folder](https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg&usp=sharing).
Files: Img/img_align_celeba.zip and Anno/identity_CelebA.txt. The separate partial whole-folder ZIP is not an input and is preserved.

The agreement restricts use to noncommercial research and redistribution apart from its internal organizational exception. The page retains identity-release-upon-research-request wording; its current author-linked Anno listing publicly includes identity_CelebA.txt. Access basis is that observed official public release plus the user's reported download after those links. No individual author grant or browser-history verification is claimed; no author was contacted. Label provenance distinguishes public release from a personal grant. Review applicable terms before sharing any derived dataset metadata, and keep faces local.

Publisher revision is unspecified. This is the exact locally acquired original aligned/cropped JPEG release identified by local hashes, not an assumed publisher checksum.

## Actual local integrity

- 202599 images and 202599 unique identity-label rows, 10177 identities. Image basenames match labels exactly. Every image read passed ZIP CRC validation.
- ZIP Data/raw/img_align_celeba.zip: SHA256 `46fb89443c578308acf364d7d379fe1b9efb793042c0af734b6112e4fd3a8c74`.
- Labels Data/raw/identity_CelebA.txt: SHA256 `c6143857c3e2630ac2da9f782e9c1232e5e59be993a9d44e8a7916c78a6158c0`.
- Provenance Data/raw/acquisition.json: SHA256 `d132868cffb4e2eba1082b4dbfbcb6de9a06d931bc184f31e07e9b01e7563eed`.
- Image root Data/raw/img_align_celeba/;202599 direct JPEGs, 1409859160 uncompressed image bytes. Raw pixels are absent from reports.
- Cache Data/cache/inventory.sqlite. Inventory defaults to direct children of this explicit flat root. A nested partial extraction also exists; it is reported as an ignored subdirectory and is preserved. --recursive-images would reject its ambiguous basenames. First recursive inventory failure is retained.

## Exclusions and scope

Inventory validates labels, missing/unlabelled/corrupt files and safe paths. It caches fingerprints by absolute path, size, mtime_ns, algorithm version; --force-rehash bypasses the cache. All2400 selected originals are independently rehashed/redecoded regardless of cache.

Exact-byte SHA256 and decoded EXIF-oriented RGB pixel SHA256 define exact-copy edges. Near-copy edges require BOTH64-bit dHash Hamming distance<=2 and 64-bit average-hash distance<=2 using Pillow LANCZOS grayscale resizing. Band indexing has complete candidate recall for the declared dHash threshold. Global connected components exclude all members with conflicting labels; otherwise retain the minimum(file SHA256, image_id) representative. Rules were fixed before any model results, without quality, ease, forgetting or test-result selection.

Actual decoded images:202599; eligible canonical images:200080; duplicate edges:2295; duplicate-component exclusions:2519; decode exclusions:0; identities with>=24 eligible images:3879. Detailed inventory, duplicate-edge/exclusion and decode-exclusion CSVs: `Runs/data_preparation/20261019T084811777926Z_phase01_prepare_8cbe91/tables/`.

Hashes can overexclude visually similar independent images and miss session siblings. Session metadata are absent; semantic photo-session independence is not certified. State no detected leakage under the declared rule. Never change exclusions after test/model results.

The100-identity count imbalance is artificial and is not a demographic fairness benchmark. Data preparation fingerprints precede modeling; later retained-training access budgets apply to the active condition's actual training set, not unused candidates. No source pixels or dataset redistribution are authorized by these reports.
