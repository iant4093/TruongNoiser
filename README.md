<div align="center">

<img src="Targets/TruongNoiserApp/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png" width="96" alt="TruongNoiser app icon">

# TruongNoiser

Noise reduction for iPhone photos at full resolution, with local Core ML models and a before/after library in Files.

[![Download IPA](https://img.shields.io/badge/Download_IPA-0A84FF?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/iant4093/TruongNoiser/releases/latest/download/TruongNoiser.ipa)

[![CI](https://github.com/iant4093/TruongNoiser/actions/workflows/ci.yml/badge.svg)](https://github.com/iant4093/TruongNoiser/actions/workflows/ci.yml)
![Platforms](https://img.shields.io/badge/iOS_27%2B-555555)

</div>

TruongNoiser removes noise without changing the photo's size, using **NAFNet (Fast)**, **CGNet (Better)** or **CGNet (Best, 8-pass)** on the phone. Set luminance and color strength, process a folder, then compare before and after; each result keeps its model and settings. **Open in TruongScaler** hands a photo to the companion app.

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/input-library.png" width="100%" alt="TruongNoiser Input library showing the sample photos available for noise reduction">
      <p align="center"><sub><b>Input library</b></sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/processed-viewer.png" width="100%" alt="TruongNoiser processed photo viewer with a before/after comparison of a saved CGNet result">
      <p align="center"><sub><b>Before and after</b></sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/output-library.png" width="100%" alt="TruongNoiser Output library showing automatically saved denoised photos">
      <p align="center"><sub><b>Output library</b></sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/model-settings.png" width="100%" alt="TruongNoiser processing settings with CGNet selected, luminance/color strengths and export controls">
      <p align="center"><sub><b>Processing settings</b></sub></p>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="docs/screenshots/detail-comparison.png" width="50%" alt="Zoomed native-resolution CGNet comparison with the unchanged noisy input on the left and saved denoised output on the right">
      <p align="center"><sub><b>Noise detail</b></sub></p>
    </td>
  </tr>
</table>

## Features

- **Models:** NAFNet-width64 SIDD and CGNet SIDD in Core ML, 256 and 512 input sizes, with pinned and SHA-256-checked weights.
- **Control:** separate luminance and color strength (80% / 100% by default), saved with every result.
- **Big photos:** disk-backed tiles with overlap, checkpoints that survive interruptions, Stop between tiles, background progress and a Live Activity.
- **Color and HDR:** linear Display P3 with HDR headroom; RAW input is developed first.
- **Export:** Linear DNG, 16-bit TIFF and PNG, HDR HEIC and JPEG, keeping EXIF and GPS.
- **Library:** Input and Output views, zoomable before/after, share, Save to Photos and Recently Deleted.

## Install

Download the IPA and sign it with your own Apple account in your sideloading tool (release IPAs are unsigned). Choose an input folder and a separate output folder in Files; keep the output's `originals/`, `metadata/` and `comparison-originals/` folders together so before/after keeps working.

## Tech

| Area | Stack |
|---|---|
| Inference | Core ML (NAFNet, CascadedGaze CGNet) |
| Imaging | Metal, Core Image, Image I/O, linear Display P3, streamed C++ DNG writer |
| App | Swift 6, SwiftUI, UIKit, security-scoped Files access, durable journals |
| Quality | SwiftLint, strict concurrency, warnings as errors, XCTest, static analysis |
| Delivery | GitHub Actions, unsigned arm64 IPA, `SHA256SUMS`, build attestations |

## Build and test

Needs a Mac with Xcode 27 and an iOS 27 simulator.

```bash
python3 scripts/fetch-models.py   # pinned, checksum-verified models
bash scripts/build.sh             # unsigned Debug and Release builds
bash scripts/package-ipa.sh       # package the IPA
```

Every push to `main` that passes CI publishes a release with `TruongNoiser.ipa`.

TruongNoiser is licensed under the [MIT License](LICENSE). Model licenses ship in the app under [Models/Notices](Targets/TruongNoiserApp/Models/Notices/).
