# Lesson 4.2 — The Format Landscape

**Module 4: Quantization** · 12 minutes · CPU

---

## Introduction

You know why fewer bytes is faster. Now: which fewer bytes?

There are half a dozen number formats in common use for inference, they are not simply ordered
from worse to better, and the wrong choice for your hardware can be slower than not quantizing at
all. This lesson gives you enough to choose one and enough to know what to verify.

## What a number format has to pay for

Any format spends its bit budget on two things:

- **Range** — how large and how small a value it can represent
- **Precision** — how finely it distinguishes nearby values

Every format is a decision about how to split those. A format with wide range and coarse precision
handles extreme values gracefully and rounds everything aggressively. A format with narrow range
and fine precision is exact until something overflows and becomes infinity.

That framing is enough. You do not need the bit layouts.

## The formats

| Format | Bytes | The one-line story |
|---|---|---|
| **FP32** | 4 | Full precision. Training's default. Rarely used for inference now |
| **FP16** | 2 | Half precision. The inference default. Narrow range — can overflow |
| **BF16** | 2 | Same size as FP16, same *range* as FP32, less precision. Overflows less. Needs newer hardware |
| **FP8** | 1 | Recent. Excellent where supported natively, unhelpful where not |
| **INT8** | 1 | Integers plus a scale factor. Broad, mature hardware support |
| **INT4** | 0.5 | Aggressive. Biggest win, largest quality risk, method choice matters most |

The FP16/BF16 pair is worth a moment. Same size, different split: BF16 sacrifices precision to
match FP32's range, which makes it much harder to overflow. That is why it became popular for
training, where values swing widely. For inference either is usually fine.

## How integer formats actually work

This is the idea to retain:

> An integer format stores small whole numbers plus a **scale factor** — a floating-point
> multiplier that maps them back to real values.

The trick that makes it viable: weights within a small group tend to have similar magnitudes. So
one scale factor can serve a whole group accurately, and you pay for it once rather than per
weight.

That is why **group size** appears in every quantization configuration.

- **Smaller groups** — more scale factors, better accuracy, larger files
- **Larger groups** — fewer scale factors, more error, smaller files

Group size 128 is the common default. And this metadata is exactly why an INT4 file is not
precisely one quarter the size of the FP16 original — the scales and zero points are real bytes.

## The hardware warning

> **⚠️ A format your hardware does not support natively must be emulated**
>
> The weights get unpacked and converted into something the arithmetic units can actually use,
> every time they are read.
>
> Sometimes that is still a clear win, because the bandwidth saved exceeds the conversion cost.
> Sometimes it is a loss, and the quantized model runs slower than the original.
>
> **The rule is procedural, not memorized: check what your target hardware supports, then
> measure.** Specific hardware generations and their format support change every year. A list
> memorized today is wrong next year; the habit of checking is permanent.

## Not everything gets quantized

Real quantization pipelines leave some parts alone. Embedding tables, normalization parameters,
and often the output projection are commonly kept at higher precision, because they are small
relative to the whole model and disproportionately sensitive to error.

This is a third reason real files exceed the theoretical size, alongside metadata and dequantization
overhead. It is also a hint about what quantization damages: not everything is equally fragile.

## Watching a group get quantized

Eight weights, quantized to INT4 (16 possible values, 0–15).

```
original:  0.42  -0.31   0.18  -0.07   0.55  -0.48   0.29   0.11

max absolute value = 0.55
scale = 0.55 / 7  = 0.0786        (7 = half the 4-bit range, signed)

quantized (round(w / scale)):
             5     -4      2      -1      7     -6      4      1

reconstructed (q × scale):
          0.393  -0.314  0.157  -0.079  0.550  -0.471  0.314  0.079

error:    0.027   0.004  0.023   0.009  0.000   0.009  0.024   0.031
```

Maximum error: about 0.031. Small relative to the values, and this is what "quantization error"
means concretely — every weight is now the nearest representable value rather than the exact one.

### Now add an outlier

Same group, but one weight is much larger:

```
original:  0.42  -0.31   0.18  -0.07   4.80  -0.48   0.29   0.11

max absolute value = 4.80
scale = 4.80 / 7 = 0.686          <-- seven times coarser

quantized:   1      0      0      0      7     -1      0      0

reconstructed:
          0.686   0.000  0.000   0.000  4.802 -0.686  0.000  0.000

error:    0.266   0.310  0.180   0.070  0.002  0.206   0.290  0.110
```

Look at what happened. One large value forced the scale coarse, and **four of the eight weights
collapsed to zero**. The outlier itself is represented almost perfectly. Everything around it was
destroyed.

Error went from ~0.03 to ~0.31 — a factor of ten — and the model's original weights were not
unusual. They were just sharing a group with something big.

Hold that thought. It is the entire motivation for one of the methods in the next lesson.

## Practice

### 1. Size arithmetic

A **7B model**. Compute the weight size in FP16, INT8, INT4, and INT4 with roughly 12% metadata
overhead.

Which fit on a **16 GB GPU** that needs 3 GB reserved for KV cache and activations?

<details>
<summary>Answer</summary>

```
FP16:              7e9 × 2    = 14.0 GB
INT8:              7e9 × 1    =  7.0 GB
INT4:              7e9 × 0.5  =  3.5 GB
INT4 + metadata:   3.5 × 1.12 ≈  3.9 GB
```

With 3 GB reserved, you have 13 GB for weights.

- **FP16 (14 GB)** — does not fit. Not close
- **INT8 (7 GB)** — fits, with 6 GB of headroom
- **INT4 (3.9 GB)** — fits, with 9.1 GB of headroom

The headroom is the interesting column. INT8 and INT4 both "fit," but INT4 leaves 50% more room
for KV cache, which module 3 established translates directly into concurrent users.
</details>

### 2. Format selection

For each target, pick a format and — more importantly — state what you would verify first:

1. A CPU-only server
2. A current NVIDIA data-centre GPU
3. An older consumer GPU

<details>
<summary>Answers</summary>

1. **CPU-only:** INT8 or INT4 via GGUF (next lesson). Verify that your CPU's instruction set
   accelerates the integer operations you are asking for, and benchmark against FP16 rather than
   assuming
2. **Current data-centre GPU:** FP8 or INT4 with AWQ. Verify native FP8 support on your specific
   generation — this is exactly where "check, do not assume" applies
3. **Older consumer GPU:** INT4 via a well-supported method. Verify that the format is not being
   emulated so heavily that you lose the bandwidth gain

The **verification step is the graded part** in every case. The format choice is a starting
hypothesis.
</details>

### 3. Group size judgment

Would group size **8** be better than group size 128?

<details>
<summary>Answer</summary>

More accurate, yes — sixteen times as many scale factors means each one fits its group much more
tightly, and the outlier problem above becomes much less damaging.

But: sixteen times more metadata, a noticeably larger file, and more dequantization work per
weight read. You are giving back some of the bandwidth saving you quantized to obtain.

Whether it is better depends entirely on whether the accuracy at group size 128 was insufficient
**for your use case**. And you can only know that by measuring — which is lesson 4.4.
</details>

## Key takeaways

- Formats trade **range** against **precision** within a fixed bit budget
- Integer formats store small integers plus a **per-group scale factor**
- **Group size** trades accuracy against metadata overhead; 128 is a common default
- Unsupported formats are **emulated**, which may or may not still be a win — verify on your
  hardware
- Sensitive layers are often left at higher precision, so real files exceed theoretical sizes
- **A single outlier in a group can destroy the precision of every other weight in it**

## What's next

Knowing you want INT4 does not tell you which weights get which scale, or how to protect the ones
that matter. That is where the quantization methods differ — and one of them exists specifically
because of the outlier you just watched cause damage.
