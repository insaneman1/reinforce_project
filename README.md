# 🚀 소형 언어 모델의 수학 추론 능력 향상을 위한 GRPO 구현 및 분석
(Implementation and Evaluation of Group Relative Policy Optimization)

본 프로젝트는 소형 언어 모델(Small Language Model)의 수학적 추론 능력을 강화학습으로 개선할 수 있는지 확인하기 위해 **Group Relative Policy Optimization (GRPO)** 알고리즘을 직접 구현하고 평가합니다. 

Qwen2.5-0.5B-Instruct 모델과 GSM8K 데이터셋을 활용하며, 별도의 Value Network 없이 그룹 내 상대적 보상(Advantage)을 계산하여 정책을 최적화합니다.

## ✨ 주요 특징 (Key Features)
- **RL 환경 정의**: LLM의 수학 문제 풀이를 State(질문+토큰), Action(다음 토큰), Reward(정답 여부)로 정의.
- **GRPO 구현**: Group Sampling, 상대적 Advantage 계산, Clipped Policy Objective 및 KL Penalty 직접 구현.
- **연산 최적화**: 4-bit 양자화 대신 BF16(bfloat16) 정밀도 로드, SDPA 및 KV Cache 적용, LoRA 학습 파이프라인 구축.
- **성능 검증**: Baseline, REINFORCE, GRPO 간의 정답률(Exact-match) 비교 및 하이퍼파라미터 안정성 분석.

## 🛠 실험 환경 및 요구사항 (Environment & Requirements)
- **플랫폼**: Google Colab / Linux
- **하드웨어**: NVIDIA GeForce RTX 4090 (24GB 이상 VRAM 권장, 본 실험은 47.37GB 환경 기준)
- **언어 및 프레임워크**: Python 3.9+, PyTorch
- **주요 라이브러리**:
  ```bash
  pip install torch transformers datasets peft accelerate
  ```

## 🚀 실행 방법 (Usage)

GRPO_Project_code.ipynb 파일 실행

## ⚙️ 하이퍼파라미터 설정 (Hyperparameters)
| 항목 | 기본값 | 비고 |
| :--- | :--- | :--- |
| **Group Size (G)** | 6 | 넉넉한 VRAM 활용 |
| **Learning Rate** | 2e-5 | 안정적인 정책 업데이트 |
| **Max Steps** | 100 | Step 70 부근에서 성능 조기 수렴 |
| **Max New Tokens** | 400 | 풀이 과정 및 정답 생성용 |
| **Clip Epsilon** | 0.2 | 정책 붕괴 방지 |
| **KL Beta** | 0.02 | Reference 모델로부터의 이탈 제어 |
| **LoRA Rank / Alpha** | 32 / 64 | 효율적인 파라미터 업데이트 |

## ⚙️ 모델 학습 과정 및 모델 파라미터
https://drive.google.com/drive/folders/1AEi0bmsP6yhBaaIEfP3y3KZgKsfXTON9?usp=sharing

## 📖 참고 문헌 (References)
- Shao, Z. et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.
- Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms.
- Qwen Team. Qwen2.5 Model Card. (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Cobbe, K. et al. GSM8K Dataset. (https://huggingface.co/datasets/openai/gsm8k)
