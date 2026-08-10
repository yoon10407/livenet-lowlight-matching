# Low-Light Enhancement × Matching Fine-tuning (LIVENet)

화질(PSNR/SSIM)은 유지하면서, 저조도 향상 모델 LIVENet을 매칭(LoFTR Inlier Ratio) 친화적으로
Fine-tuning하는 방법을 연구한 프로젝트입니다.

숭실대학교 AI소프트웨어학부 컴퓨터비전 텀프로젝트 (가반 17팀, CV26-1) — 김대원, 윤재열

## 핵심 결과

| Model | PSNR | SSIM | LOL 20° | LOL 30° | Night Total | Night Hard |
|---|---|---|---|---|---|---|
| Original | 7.77 | 0.191 | 0.378 | 0.000 | 0.719 | 0.788 |
| Zero-DCE | 14.80 | 0.561 | 0.697 | 0.509 | 0.682 | 0.758 |
| Base (LIVENet) | 20.45 | 0.710 | 0.666 | 0.532 | 0.658 | 0.770 |
| FT-Sobel | 20.36 | 0.707 | 0.684 | 0.588 | 0.688 | 0.761 |
| **FT-Sobel-Perc** | 20.42 | 0.752 | 0.685 | 0.548 | **0.712** | **0.801** |
| FT-Final | 20.19 | 0.760 | 0.681 | 0.567 | 0.647 | 0.712 |

- **FT-Sobel**: 구조 변경 없이 Sobel edge loss만 추가 — 화질 거의 유지, LOL 회전 각도 전 구간에서 Inlier 개선 (난이도가 높을수록 개선폭 확대)
- **FT-Sobel-Perc**: Perceptual(LPIPS/VGG) loss 추가 — 야간 실환경 11쌍 실측에서 향상 모델 중 1위, 특히 Hard 장면에서 Original까지 능가. SSIM도 함께 개선(구조적 유사성 차원)
- **FT-Final**: 구조 수정(hf_branch) + confidence + Sobel + Perceptual + FFT 손실 결합 — LOL 통제실험에서는 최고 성능이지만, 야간 실환경에서는 유일하게 Base보다 낮음(Occam's Razor: 손실을 많이 쌓을수록 좋은 게 아님)

최종 선택 모델: **FT-Sobel-Perc**
(LOL은 통제된 약한 난이도까지만 커버, 실제 환경의 복잡한 조건까지 일반화하려면 Perceptual loss가 추가로 필요함을 시사)

## 파일 구성

| 파일 | 설명 |
|---|---|
| `finetune_sobel.py` | Sobel edge loss 기반 fine-tuning |
| `finetune_sobel_perc.py` | Sobel + Perceptual(LPIPS) loss 기반 fine-tuning |
| `finetune_final.py` | 구조 수정(hf_branch) + confidence + Sobel + Perceptual + FFT 결합 fine-tuning |
| `finetune_seq.py` | 순차적(sequential) fine-tuning — ft_sobel_perc 체크포인트에서 hf_branch+FFT 추가 학습 |
| `finetune_conf.py` | Confidence loss 기반 fine-tuning (ablation, 5개 변형 — 효과 미미로 실패 사례) |
| `eval_psnr_ssim.py` | PSNR / SSIM 측정 |
| `eval_final.py` | LOL eval15 각도별(10°~30°) Inlier Ratio 평가 |
| `eval_night_final.py` | 야간 실측 11쌍(easy/mid/hard) Inlier Ratio 평가 |
| `visualize_matches.py` | 매칭 시각화(match-line, inlier ratio) figure 생성 |
| `blocks.py` | LIVENet 모델 구조 (hf_branch 추가 버전) |
| `blocks_backup.py` | LIVENet 모델 구조 (원본) |

## 사용 모델

- **LIVENet**: 저조도 이미지 향상 모델 (GrayEncoder+ResidualEncoder Generator + Refiner), 본 연구의 Fine-tuning 대상
- **LoFTR**: Transformer 기반 이미지 매칭 모델, 가중치 고정(frozen) 후 손실 계산·평가에만 사용

## 평가 지표

- **PSNR / SSIM**: 향상 이미지와 GT(정상조도 정답 이미지) 사이의 화질 유사도
- **Inlier Ratio**: LoFTR 매칭점 중 RANSAC(`cv2.findHomography`, threshold=3.0) 기하 검증을 통과한 비율

## 데이터셋

- **LOL eval15**: 공개 저조도 향상 벤치마크(15장, GT 존재). 평가 시 인위적 회전(10°~30°)을 부여해 시점차를 만듦 — 원본은 정렬된 쌍이라 모델 간 차이가 드러나지 않기 때문
- **야간 캠퍼스 실측 11쌍**: GT 없이 실제 시점차가 있는 직접 촬영 데이터, easy/mid/hard로 분류

## 실험 환경

Windows RTX 4090 lab server (Tailscale SSH), 시스템 base Python (conda 미사용), PyTorch 2.6.0+cu124
