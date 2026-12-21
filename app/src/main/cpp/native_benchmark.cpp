#include <jni.h>

#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <atomic>
#include <random>
#include <vector>

namespace {

constexpr float kRmsEpsilon = 1e-5f;
std::atomic<bool> gCancelRequested{false};

float gelu(float value) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    const float x3 = value * value * value;
    return 0.5f * value *
           (1.0f + std::tanh(kSqrtTwoOverPi *
                             (value + 0.044715f * x3)));
}

float geluDerivative(float value) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    const float inner = kSqrtTwoOverPi *
                        (value + 0.044715f * value * value * value);
    const float tanhInner = std::tanh(inner);
    const float derivativeInner =
        kSqrtTwoOverPi *
        (1.0f + 3.0f * 0.044715f * value * value);
    return 0.5f * (1.0f + tanhInner) +
           0.5f * value * (1.0f - tanhInner * tanhInner) *
           derivativeInner;
}

void rmsNormalize(
    const std::vector<float>& input,
    std::vector<float>& output,
    std::int32_t sequenceLength,
    std::int32_t hiddenSize
) {
    for (std::int32_t t = 0; t < sequenceLength; ++t) {
        float sumSquares = 0.0f;
        for (std::int32_t h = 0; h < hiddenSize; ++h) {
            const float value = input[t * hiddenSize + h];
            sumSquares += value * value;
        }
        const float rms =
            std::sqrt(sumSquares / static_cast<float>(hiddenSize) +
                      kRmsEpsilon);
        for (std::int32_t h = 0; h < hiddenSize; ++h) {
            output[t * hiddenSize + h] =
                input[t * hiddenSize + h] / rms;
        }
    }
}

void rmsBackward(
    const std::vector<float>& input,
    const std::vector<float>& output,
    const std::vector<float>& gradientOutput,
    std::vector<float>& gradientInput,
    std::int32_t sequenceLength,
    std::int32_t hiddenSize
) {
    for (std::int32_t t = 0; t < sequenceLength; ++t) {
        float sumSquares = 0.0f;
        for (std::int32_t h = 0; h < hiddenSize; ++h) {
            const float value = input[t * hiddenSize + h];
            sumSquares += value * value;
        }
        const float rms =
            std::sqrt(sumSquares / static_cast<float>(hiddenSize) +
                      kRmsEpsilon);
        const float inverseRms = 1.0f / rms;
        float dot = 0.0f;
        for (std::int32_t h = 0; h < hiddenSize; ++h) {
            const float base = t * hiddenSize + h;
            dot += gradientOutput[base] * output[base];
        }
        for (std::int32_t h = 0; h < hiddenSize; ++h) {
            const float base = t * hiddenSize + h;
            gradientInput[base] =
                (gradientOutput[base] - dot * output[base] /
                                           static_cast<float>(hiddenSize)) *
                inverseRms;
        }
    }
}

struct Transformer {
    std::int32_t vocabSize;
    std::int32_t hiddenSize;
    std::int32_t mlpSize;
    std::int32_t headCount;
    std::int32_t headSize;
    std::int32_t sequenceLength;

    std::vector<float> embedding;
    std::vector<float> position;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> w1;
    std::vector<float> w2;

    std::vector<float> gradEmbedding;
    std::vector<float> gradPosition;
    std::vector<float> gradWq;
    std::vector<float> gradWk;
    std::vector<float> gradWv;
    std::vector<float> gradWo;
    std::vector<float> gradW1;
    std::vector<float> gradW2;

    Transformer(
        std::int32_t vocab,
        std::int32_t hidden,
        std::int32_t seq
    ) : vocabSize(vocab),
        hiddenSize(hidden),
        mlpSize(hidden * 2),
        headCount(hidden >= 8 ? 4 : 1),
        headSize(hidden / headCount),
        sequenceLength(seq) {
        std::mt19937 rng(1234567);
        const float scale = 0.12f;
        std::uniform_real_distribution<float> distribution(-scale, scale);

        const auto init = [&](std::vector<float>& values) {
            for (float& value : values) {
                value = distribution(rng);
            }
        };

        embedding.assign(vocabSize * hiddenSize, 0.0f);
        position.assign(sequenceLength * hiddenSize, 0.0f);
        wq.assign(hiddenSize * hiddenSize, 0.0f);
        wk.assign(hiddenSize * hiddenSize, 0.0f);
        wv.assign(hiddenSize * hiddenSize, 0.0f);
        wo.assign(hiddenSize * hiddenSize, 0.0f);
        w1.assign(hiddenSize * mlpSize, 0.0f);
        w2.assign(mlpSize * hiddenSize, 0.0f);

        init(embedding);
        init(position);
        init(wq);
        init(wk);
        init(wv);
        init(wo);
        init(w1);
        init(w2);

        gradEmbedding.assign(embedding.size(), 0.0f);
        gradPosition.assign(position.size(), 0.0f);
        gradWq.assign(wq.size(), 0.0f);
        gradWk.assign(wk.size(), 0.0f);
        gradWv.assign(wv.size(), 0.0f);
        gradWo.assign(wo.size(), 0.0f);
        gradW1.assign(w1.size(), 0.0f);
        gradW2.assign(w2.size(), 0.0f);
    }
};

struct TrainingWorkspace {
    std::vector<float> embedded;
    std::vector<float> rms1;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attention;
    std::vector<float> projected;
    std::vector<float> residual1;
    std::vector<float> rms2;
    std::vector<float> mlpPre;
    std::vector<float> mlpInput;
    std::vector<float> residual2;
    std::vector<float> rms3;
    std::vector<float> attentionWeights;
    std::vector<float> gradRms3;
    std::vector<float> gradResidual2;
    std::vector<float> gradResidual1;
    std::vector<float> gradMlpActivated;
    std::vector<float> gradMlpInput;
    std::vector<float> gradRms2;
    std::vector<float> gradResidual1FromRms;
    std::vector<float> gradAttention;
    std::vector<float> gradProjected;
    std::vector<float> gradQ;
    std::vector<float> gradK;
    std::vector<float> gradV;
    std::vector<float> gradRms1;
    std::vector<float> gradEmbedded;
    std::vector<float> scores;
    std::vector<float> logits;
    std::vector<float> gradSoftmax;

    TrainingWorkspace(const Transformer& model)
        : embedded(model.sequenceLength * model.hiddenSize),
          rms1(model.sequenceLength * model.hiddenSize),
          q(model.sequenceLength * model.hiddenSize),
          k(model.sequenceLength * model.hiddenSize),
          v(model.sequenceLength * model.hiddenSize),
          attention(model.sequenceLength * model.hiddenSize),
          projected(model.sequenceLength * model.hiddenSize),
          residual1(model.sequenceLength * model.hiddenSize),
          rms2(model.sequenceLength * model.hiddenSize),
          mlpPre(model.sequenceLength * model.mlpSize),
          mlpInput(model.sequenceLength * model.mlpSize),
          residual2(model.sequenceLength * model.hiddenSize),
          rms3(model.sequenceLength * model.hiddenSize),
          attentionWeights(model.sequenceLength * model.sequenceLength *
                           model.headCount),
          gradRms3(model.sequenceLength * model.hiddenSize),
          gradResidual2(model.sequenceLength * model.hiddenSize),
          gradResidual1(model.sequenceLength * model.hiddenSize),
          gradMlpActivated(model.sequenceLength * model.mlpSize),
          gradMlpInput(model.sequenceLength * model.mlpSize),
          gradRms2(model.sequenceLength * model.hiddenSize),
          gradResidual1FromRms(model.sequenceLength * model.hiddenSize),
          gradAttention(model.sequenceLength * model.hiddenSize),
          gradProjected(model.sequenceLength * model.hiddenSize),
          gradQ(model.sequenceLength * model.hiddenSize),
          gradK(model.sequenceLength * model.hiddenSize),
          gradV(model.sequenceLength * model.hiddenSize),
          gradRms1(model.sequenceLength * model.hiddenSize),
          gradEmbedded(model.sequenceLength * model.hiddenSize),
          scores(model.sequenceLength),
          logits(model.vocabSize),
          gradSoftmax(model.sequenceLength) {}
};

struct StepTimings {
    double forwardSeconds = 0.0;
    double backwardSeconds = 0.0;
};

double calculateLoss(
    Transformer& model,
    const std::vector<std::int32_t>& tokens,
    TrainingWorkspace& workspace,
    StepTimings& timings
) {
    const std::int32_t tCount = model.sequenceLength;
    const std::int32_t hSize = model.hiddenSize;
    const std::int32_t mSize = model.mlpSize;

    std::vector<float>& embedded = workspace.embedded;
    std::vector<float>& rms1 = workspace.rms1;
    std::vector<float>& q = workspace.q;
    std::vector<float>& k = workspace.k;
    std::vector<float>& v = workspace.v;
    std::vector<float>& attention = workspace.attention;
    std::vector<float>& projected = workspace.projected;
    std::vector<float>& residual1 = workspace.residual1;
    std::vector<float>& rms2 = workspace.rms2;
    std::vector<float>& mlpPre = workspace.mlpPre;
    std::vector<float>& mlpInput = workspace.mlpInput;
    std::vector<float>& residual2 = workspace.residual2;
    std::vector<float>& rms3 = workspace.rms3;
    std::vector<float>& attentionWeights = workspace.attentionWeights;
    std::vector<float>& gradRms3 = workspace.gradRms3;
    std::vector<float>& gradResidual2 = workspace.gradResidual2;
    std::vector<float>& gradResidual1 = workspace.gradResidual1;
    std::vector<float>& gradMlpActivated = workspace.gradMlpActivated;
    std::vector<float>& gradMlpInput = workspace.gradMlpInput;
    std::vector<float>& gradRms2 = workspace.gradRms2;
    std::vector<float>& gradResidual1FromRms =
        workspace.gradResidual1FromRms;
    std::vector<float>& gradAttention = workspace.gradAttention;
    std::vector<float>& gradProjected = workspace.gradProjected;
    std::vector<float>& gradQ = workspace.gradQ;
    std::vector<float>& gradK = workspace.gradK;
    std::vector<float>& gradV = workspace.gradV;
    std::vector<float>& gradRms1 = workspace.gradRms1;
    std::vector<float>& gradEmbedded = workspace.gradEmbedded;
    std::vector<float>& scores = workspace.scores;
    std::vector<float>& logits = workspace.logits;
    std::vector<float>& gradSoftmax = workspace.gradSoftmax;

    std::fill(attention.begin(), attention.end(), 0.0f);
    std::fill(gradRms3.begin(), gradRms3.end(), 0.0f);
    std::fill(gradResidual1.begin(), gradResidual1.end(), 0.0f);
    std::fill(gradMlpActivated.begin(), gradMlpActivated.end(), 0.0f);
    std::fill(gradMlpInput.begin(), gradMlpInput.end(), 0.0f);
    std::fill(gradAttention.begin(), gradAttention.end(), 0.0f);
    std::fill(gradProjected.begin(), gradProjected.end(), 0.0f);
    std::fill(gradQ.begin(), gradQ.end(), 0.0f);
    std::fill(gradK.begin(), gradK.end(), 0.0f);
    std::fill(gradV.begin(), gradV.end(), 0.0f);
    std::fill(gradRms1.begin(), gradRms1.end(), 0.0f);

    std::fill(model.gradEmbedding.begin(), model.gradEmbedding.end(), 0.0f);
    std::fill(model.gradPosition.begin(), model.gradPosition.end(), 0.0f);
    std::fill(model.gradWq.begin(), model.gradWq.end(), 0.0f);
    std::fill(model.gradWk.begin(), model.gradWk.end(), 0.0f);
    std::fill(model.gradWv.begin(), model.gradWv.end(), 0.0f);
    std::fill(model.gradWo.begin(), model.gradWo.end(), 0.0f);
    std::fill(model.gradW1.begin(), model.gradW1.end(), 0.0f);
    std::fill(model.gradW2.begin(), model.gradW2.end(), 0.0f);

    const auto forwardStart = std::chrono::steady_clock::now();
    for (std::int32_t t = 0; t < tCount; ++t) {
        const std::int32_t token = tokens[t];
        for (std::int32_t h = 0; h < hSize; ++h) {
            const std::size_t base = static_cast<std::size_t>(t * hSize + h);
            embedded[base] =
                model.embedding[static_cast<std::size_t>(token * hSize + h)] +
                model.position[base];
        }
    }

    rmsNormalize(embedded, rms1, tCount, hSize);

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t h = 0; h < hSize; ++h) {
            float qValue = 0.0f;
            float kValue = 0.0f;
            float vValue = 0.0f;
            for (std::int32_t j = 0; j < hSize; ++j) {
                const float input = rms1[t * hSize + j];
                qValue += input * model.wq[j * hSize + h];
                kValue += input * model.wk[j * hSize + h];
                vValue += input * model.wv[j * hSize + h];
            }
            q[t * hSize + h] = qValue;
            k[t * hSize + h] = kValue;
            v[t * hSize + h] = vValue;
        }
    }

    const float scale =
        1.0f / std::sqrt(static_cast<float>(model.headSize));
    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t head = 0; head < model.headCount; ++head) {
            const std::int32_t offset = head * model.headSize;
            float maxScore = -1e30f;
            for (std::int32_t s = 0; s <= t; ++s) {
                float score = 0.0f;
                for (std::int32_t d = 0; d < model.headSize; ++d) {
                    score += q[t * hSize + offset + d] *
                             k[s * hSize + offset + d] * scale;
                }
                scores[s] = score;
                maxScore = std::max(maxScore, score);
            }
            float denominator = 0.0f;
            for (std::int32_t s = 0; s <= t; ++s) {
                const float weight =
                    std::exp(scores[s] - maxScore);
                scores[s] = weight;
                denominator += weight;
            }
            for (std::int32_t s = 0; s <= t; ++s) {
                const float weight =
                    denominator > 0.0f ? scores[s] / denominator : 0.0f;
                attentionWeights[
                    (t * tCount + s) * model.headCount + head
                ] = weight;
                for (std::int32_t d = 0; d < model.headSize; ++d) {
                    attention[t * hSize + offset + d] +=
                        weight * v[s * hSize + offset + d];
                }
            }
        }
    }

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t h = 0; h < hSize; ++h) {
            float value = 0.0f;
            for (std::int32_t j = 0; j < hSize; ++j) {
                value += attention[t * hSize + j] *
                         model.wo[j * hSize + h];
            }
            projected[t * hSize + h] = value;
            residual1[t * hSize + h] =
                embedded[t * hSize + h] + value;
        }
    }

    rmsNormalize(residual1, rms2, tCount, hSize);

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t m = 0; m < mSize; ++m) {
            float value = 0.0f;
            for (std::int32_t h = 0; h < hSize; ++h) {
                value += rms2[t * hSize + h] *
                         model.w1[h * mSize + m];
            }
            mlpPre[t * mSize + m] = value;
            mlpInput[t * mSize + m] = gelu(value);
        }
    }

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t h = 0; h < hSize; ++h) {
            float value = 0.0f;
            for (std::int32_t m = 0; m < mSize; ++m) {
                value += mlpInput[t * mSize + m] *
                         model.w2[m * hSize + h];
            }
            residual2[t * hSize + h] =
                residual1[t * hSize + h] + value;
        }
    }

    rmsNormalize(residual2, rms3, tCount, hSize);

    double totalLoss = 0.0;
    const auto lossStart = std::chrono::steady_clock::now();

    for (std::int32_t t = 0; t < tCount - 1; ++t) {
        const auto tokenForwardStart = std::chrono::steady_clock::now();
        float maxLogit = -1e30f;
        for (std::int32_t v = 0; v < model.vocabSize; ++v) {
            float logit = 0.0f;
            for (std::int32_t h = 0; h < hSize; ++h) {
                logit += rms3[t * hSize + h] *
                         model.embedding[v * hSize + h];
            }
            logits[v] = logit;
            maxLogit = std::max(maxLogit, logit);
        }
        float sumExp = 0.0f;
        for (float& logit : logits) {
            logit = std::exp(logit - maxLogit);
            sumExp += logit;
        }
        const std::int32_t target = tokens[t + 1];
        const float probability =
            sumExp > 0.0f ? logits[target] / sumExp : 1e-7f;
        totalLoss -= std::log(std::max(probability, 1e-7f));

        for (float& logit : logits) {
            logit = sumExp > 0.0f ? logit / sumExp : 0.0f;
        }
        const auto tokenBackwardStart = std::chrono::steady_clock::now();
        timings.forwardSeconds += std::chrono::duration<double>(
            tokenBackwardStart - tokenForwardStart
        ).count();

        for (std::int32_t v = 0; v < model.vocabSize; ++v) {
            const float grad =
                logits[v] -
                (v == target ? 1.0f : 0.0f);
            for (std::int32_t h = 0; h < hSize; ++h) {
                model.gradEmbedding[v * hSize + h] +=
                    grad * rms3[t * hSize + h];
                gradRms3[t * hSize + h] +=
                    grad * model.embedding[v * hSize + h];
            }
        }
        timings.backwardSeconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tokenBackwardStart
        ).count();
    }
    const auto backwardStart = std::chrono::steady_clock::now();
    timings.forwardSeconds += std::chrono::duration<double>(
        lossStart - forwardStart
    ).count();

    rmsBackward(
        residual2,
        rms3,
        gradRms3,
        gradResidual2,
        tCount,
        hSize
    );

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t m = 0; m < mSize; ++m) {
            float gradient = 0.0f;
            for (std::int32_t h = 0; h < hSize; ++h) {
                gradient += gradResidual2[t * hSize + h] *
                            model.w2[m * hSize + h];
            }
            gradMlpActivated[t * mSize + m] = gradient;
        }
        for (std::int32_t m = 0; m < mSize; ++m) {
            float gradient = 0.0f;
            for (std::int32_t h = 0; h < hSize; ++h) {
                const float value = gradResidual2[t * hSize + h];
                model.gradW2[m * hSize + h] +=
                    mlpInput[t * mSize + m] * value;
            }
            const float x = mlpPre[t * mSize + m];
            gradient = gradMlpActivated[t * mSize + m];
            gradMlpInput[t * mSize + m] = gradient *
                geluDerivative(x);
        }
    }

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t h = 0; h < hSize; ++h) {
            float value = gradResidual2[t * hSize + h];
            gradResidual1[t * hSize + h] += value;
        }
        for (std::int32_t h = 0; h < hSize; ++h) {
            float value = 0.0f;
            for (std::int32_t m = 0; m < mSize; ++m) {
                value += gradMlpInput[t * mSize + m] *
                         model.w1[h * mSize + m];
                model.gradW1[h * mSize + m] +=
                    rms2[t * hSize + h] *
                    gradMlpInput[t * mSize + m];
            }
            gradRms2[t * hSize + h] = value;
        }
    }
    rmsBackward(
        residual1,
        rms2,
        gradRms2,
        gradResidual1FromRms,
        tCount,
        hSize
    );
    for (std::int32_t i = 0; i < tCount * hSize; ++i) {
        gradResidual1[i] += gradResidual1FromRms[i];
    }

    // Attention and residual gradients.
    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t h = 0; h < hSize; ++h) {
            gradProjected[t * hSize + h] =
                gradResidual1[t * hSize + h];
        }
        for (std::int32_t h = 0; h < hSize; ++h) {
            for (std::int32_t j = 0; j < hSize; ++j) {
                model.gradWo[j * hSize + h] +=
                    attention[t * hSize + j] *
                    gradProjected[t * hSize + h];
                gradAttention[t * hSize + j] +=
                    model.wo[j * hSize + h] *
                    gradProjected[t * hSize + h];
            }
        }
    }

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t head = 0; head < model.headCount; ++head) {
            const std::int32_t offset = head * model.headSize;
            for (std::int32_t s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (std::int32_t d = 0; d < model.headSize; ++d) {
                    dot += gradAttention[t * hSize + offset + d] *
                           v[s * hSize + offset + d];
                    gradV[s * hSize + offset + d] +=
                        attentionWeights[
                            (t * tCount + s) * model.headCount + head
                        ] *
                        gradAttention[t * hSize + offset + d];
                }
                gradSoftmax[s] = dot;
            }
            float weightedDot = 0.0f;
            for (std::int32_t s = 0; s <= t; ++s) {
                const float weight =
                    attentionWeights[
                        (t * tCount + s) * model.headCount + head
                    ];
                weightedDot += weight * gradSoftmax[s];
            }
            for (std::int32_t s = 0; s <= t; ++s) {
                const float weight =
                    attentionWeights[
                        (t * tCount + s) * model.headCount + head
                    ];
                const float ds =
                    weight * (gradSoftmax[s] - weightedDot);
                for (std::int32_t d = 0; d < model.headSize; ++d) {
                    gradQ[t * hSize + offset + d] +=
                        ds * k[s * hSize + offset + d] * scale;
                    gradK[s * hSize + offset + d] +=
                        ds * q[t * hSize + offset + d] * scale;
                }
            }
        }
    }

    for (std::int32_t t = 0; t < tCount; ++t) {
        for (std::int32_t h = 0; h < hSize; ++h) {
            gradRms1[t * hSize + h] +=
                gradResidual1[t * hSize + h];
            for (std::int32_t j = 0; j < hSize; ++j) {
                model.gradWq[j * hSize + h] +=
                    rms1[t * hSize + j] * gradQ[t * hSize + h];
                model.gradWk[j * hSize + h] +=
                    rms1[t * hSize + j] * gradK[t * hSize + h];
                model.gradWv[j * hSize + h] +=
                    rms1[t * hSize + j] * gradV[t * hSize + h];
                gradRms1[t * hSize + j] +=
                    model.wq[j * hSize + h] * gradQ[t * hSize + h] +
                    model.wk[j * hSize + h] * gradK[t * hSize + h] +
                    model.wv[j * hSize + h] * gradV[t * hSize + h];
            }
        }
    }

    rmsBackward(
        embedded,
        rms1,
        gradRms1,
        gradEmbedded,
        tCount,
        hSize
    );
    for (std::int32_t t = 0; t < tCount; ++t) {
        const std::int32_t token = tokens[t];
        for (std::int32_t h = 0; h < hSize; ++h) {
            model.gradEmbedding[token * hSize + h] +=
                gradEmbedded[t * hSize + h];
            model.gradPosition[t * hSize + h] +=
                gradEmbedded[t * hSize + h];
        }
    }

    timings.backwardSeconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - backwardStart
        ).count();
    return totalLoss / static_cast<double>(tCount - 1);
}

void adamUpdate(
    std::vector<float>& parameter,
    std::vector<float>& gradient,
    std::vector<float>& firstMoment,
    std::vector<float>& secondMoment,
    std::int32_t step
) {
    constexpr float learningRate = 3e-3f;
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.95f;
    constexpr float epsilon = 1e-8f;
    constexpr float weightDecay = 0.01f;
    const float beta1Correction =
        1.0f - std::pow(beta1, static_cast<float>(step));
    const float beta2Correction =
        1.0f - std::pow(beta2, static_cast<float>(step));

    for (std::size_t i = 0; i < parameter.size(); ++i) {
        firstMoment[i] =
            beta1 * firstMoment[i] + (1.0f - beta1) * gradient[i];
        secondMoment[i] =
            beta2 * secondMoment[i] +
            (1.0f - beta2) * gradient[i] * gradient[i];
        const float update =
            learningRate * (firstMoment[i] / beta1Correction) /
            (std::sqrt(secondMoment[i] / beta2Correction) + epsilon);
        parameter[i] -= update + learningRate * weightDecay * parameter[i];
    }
}

std::vector<float> mEmbedding;
std::vector<float> vEmbedding;
std::vector<float> mPosition;
std::vector<float> vPosition;
std::vector<float> mWq;
std::vector<float> vWq;
std::vector<float> mWk;
std::vector<float> vWk;
std::vector<float> mWv;
std::vector<float> vWv;
std::vector<float> mWo;
std::vector<float> vWo;
std::vector<float> mW1;
std::vector<float> vW1;
std::vector<float> mW2;
std::vector<float> vW2;

void resetAdamState() {
    mEmbedding.clear();
    vEmbedding.clear();
    mPosition.clear();
    vPosition.clear();
    mWq.clear();
    vWq.clear();
    mWk.clear();
    vWk.clear();
    mWv.clear();
    vWv.clear();
    mWo.clear();
    vWo.clear();
    mW1.clear();
    vW1.clear();
    mW2.clear();
    vW2.clear();
}

void applyAdam(Transformer& model, std::int32_t step) {

    const auto ensureMoment = [](std::vector<float>& moment,
                                 std::size_t size) {
        if (moment.size() != size) {
            moment.assign(size, 0.0f);
        }
    };
    ensureMoment(mEmbedding, model.embedding.size());
    ensureMoment(vEmbedding, model.embedding.size());
    ensureMoment(mPosition, model.position.size());
    ensureMoment(vPosition, model.position.size());
    ensureMoment(mWq, model.wq.size());
    ensureMoment(vWq, model.wq.size());
    ensureMoment(mWk, model.wk.size());
    ensureMoment(vWk, model.wk.size());
    ensureMoment(mWv, model.wv.size());
    ensureMoment(vWv, model.wv.size());
    ensureMoment(mWo, model.wo.size());
    ensureMoment(vWo, model.wo.size());
    ensureMoment(mW1, model.w1.size());
    ensureMoment(vW1, model.w1.size());
    ensureMoment(mW2, model.w2.size());
    ensureMoment(vW2, model.w2.size());

    adamUpdate(model.embedding, model.gradEmbedding,
               mEmbedding, vEmbedding, step);
    adamUpdate(model.position, model.gradPosition,
               mPosition, vPosition, step);
    adamUpdate(model.wq, model.gradWq, mWq, vWq, step);
    adamUpdate(model.wk, model.gradWk, mWk, vWk, step);
    adamUpdate(model.wv, model.gradWv, mWv, vWv, step);
    adamUpdate(model.wo, model.gradWo, mWo, vWo, step);
    adamUpdate(model.w1, model.gradW1, mW1, vW1, step);
    adamUpdate(model.w2, model.gradW2, mW2, vW2, step);
}

}  // namespace

extern "C" JNIEXPORT jobject JNICALL
Java_com_mobiletraining_app_BenchmarkNative_runSmokeBenchmark(
    JNIEnv* env,
    jobject /* this */,
    jint matrix_size,
    jint iterations,
    jint synthetic_units_per_iteration
) {
    if (matrix_size <= 0 || iterations <= 0 ||
        synthetic_units_per_iteration <= 0) {
        return nullptr;
    }

    const std::int32_t n = matrix_size;
    std::vector<float> input(static_cast<std::size_t>(n), 1.0f);
    std::vector<float> output(static_cast<std::size_t>(n), 0.0f);
    std::uint64_t checksum = 0;

    const auto start = std::chrono::steady_clock::now();
    for (std::int32_t step = 0; step < iterations; ++step) {
        const float scale = 1.0f + static_cast<float>(step % 64) * 0.0001f;
        for (std::int32_t row = 0; row < n; ++row) {
            float value = 0.0f;
            for (std::int32_t column = 0; column < n; ++column) {
                value += input[static_cast<std::size_t>(column)] * scale *
                         (1.0f + static_cast<float>((row + column) & 31) *
                                      0.00001f);
            }
            output[static_cast<std::size_t>(row)] = value;
        }
        checksum += static_cast<std::uint64_t>(
            static_cast<std::int64_t>(output[step % n] * 1000.0f)
        );
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(end - start).count();
    const std::int64_t processedUnits =
        static_cast<std::int64_t>(iterations) *
        synthetic_units_per_iteration;
    const double throughput =
        elapsed > 0.0 ? static_cast<double>(processedUnits) / elapsed : 0.0;

    jclass resultClass = env->FindClass(
        "com/mobiletraining/app/BenchmarkNative$BenchmarkResult"
    );
    jmethodID constructor = env->GetMethodID(
        resultClass,
        "<init>",
        "(DJDJ)V"
    );
    return env->NewObject(
        resultClass,
        constructor,
        elapsed,
        static_cast<jlong>(processedUnits),
        throughput,
        static_cast<jlong>(checksum)
    );
}

extern "C" JNIEXPORT jobject JNICALL
Java_com_mobiletraining_app_BenchmarkNative_runTransformerBenchmark(
    JNIEnv* env,
    jobject /* this */,
    jint vocab_size,
    jint hidden_size,
    jint sequence_length,
    jint iterations
) {
    if (vocab_size < 8 || hidden_size < 4 ||
        sequence_length < 8 || iterations < 1) {
        return nullptr;
    }

    Transformer model(
        vocab_size,
        hidden_size,
        sequence_length
    );
    resetAdamState();
    TrainingWorkspace workspace(model);
    StepTimings timings;
    std::vector<std::int32_t> tokens(
        static_cast<std::size_t>(sequence_length)
    );
    for (std::int32_t t = 0; t < sequence_length; ++t) {
        tokens[t] =
            (t * 17 + (t * t) % 11) % vocab_size;
    }

    const auto start = std::chrono::steady_clock::now();
    double lossStart = 0.0;
    double lossEnd = 0.0;
    double optimizerSeconds = 0.0;
    std::int32_t completedIterations = 0;
    for (std::int32_t step = 1; step <= iterations; ++step) {
        if (gCancelRequested.load(std::memory_order_relaxed)) {
            break;
        }
        const double loss =
            calculateLoss(model, tokens, workspace, timings);
        if (step == 1) {
            lossStart = loss;
        }
        lossEnd = loss;
        const auto optimizerStart = std::chrono::steady_clock::now();
        applyAdam(model, step);
        optimizerSeconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - optimizerStart
        ).count();
        completedIterations = step;
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(end - start).count();
    const std::int64_t effectiveTokens =
        static_cast<std::int64_t>(completedIterations) *
        static_cast<std::int64_t>(sequence_length - 1);
    const double effectiveTokensPerSecond =
        elapsed > 0.0
            ? static_cast<double>(effectiveTokens) / elapsed
            : 0.0;

    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < model.embedding.size(); ++i) {
        checksum =
            (checksum * 1315423911u) ^
            static_cast<std::uint64_t>(
                static_cast<std::int64_t>(model.embedding[i] * 100000.0f)
            );
    }

    jclass resultClass = env->FindClass(
        "com/mobiletraining/app/BenchmarkNative$TrainingResult"
    );
    jmethodID constructor = env->GetMethodID(
        resultClass,
        "<init>",
        "(DJDDDDDDJIZ)V"
    );
    jobject result = env->NewObject(
        resultClass,
        constructor,
        elapsed,
        static_cast<jlong>(effectiveTokens),
        effectiveTokensPerSecond,
        lossStart,
        lossEnd,
        timings.forwardSeconds,
        timings.backwardSeconds,
        optimizerSeconds,
        static_cast<jlong>(checksum),
        static_cast<jint>(completedIterations),
        static_cast<jboolean>(completedIterations < iterations)
    );
    gCancelRequested.store(false, std::memory_order_relaxed);
    return result;
}

extern "C" JNIEXPORT void JNICALL
Java_com_mobiletraining_app_BenchmarkNative_resetTrainingCancellation(
    JNIEnv* /* env */,
    jobject /* this */
) {
    gCancelRequested.store(false, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_mobiletraining_app_BenchmarkNative_requestTrainingCancellation(
    JNIEnv* /* env */,
    jobject /* this */
) {
    gCancelRequested.store(true, std::memory_order_relaxed);
}

#ifndef __ANDROID__
int main() {
    Transformer model(128, 16, 64);
    resetAdamState();
    TrainingWorkspace workspace(model);
    StepTimings timings;
    std::vector<std::int32_t> tokens(64);
    for (std::int32_t t = 0; t < 64; ++t) {
        tokens[t] = (t * 17 + (t * t) % 11) % 128;
    }
    constexpr std::int32_t iterations = 200;
    double optimizerSeconds = 0.0;
    double startLoss = 0.0;
    double endLoss = 0.0;
    for (std::int32_t step = 1; step <= iterations; ++step) {
        const double loss = calculateLoss(model, tokens, workspace, timings);
        if (step == 1) {
            startLoss = loss;
        }
        endLoss = loss;
        const auto optimizerStart = std::chrono::steady_clock::now();
        applyAdam(model, step);
        optimizerSeconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - optimizerStart
        ).count();
    }
    const double totalSeconds =
        timings.forwardSeconds + timings.backwardSeconds + optimizerSeconds;
    std::printf(
        "training-loss %.6f -> %.6f; effective-token/s %.1f; forward %.3f s; backward %.3f s; optimizer %.3f s\n",
        startLoss,
        endLoss,
        (iterations * 63.0) / totalSeconds,
        timings.forwardSeconds,
        timings.backwardSeconds,
        optimizerSeconds
    );
    return endLoss < startLoss ? 0 : 1;
}
#endif
