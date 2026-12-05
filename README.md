# Label-Efficient Visual Recognition

## A Comparative Study of Self-Supervised Learning, Transfer Learning, and Supervised Training

**Course:** CMP722 - Advanced Computer Vision

---

## 1. Project Overview

This project investigates the effectiveness of different visual
representation learning strategies under varying levels of labeled
data availability.

The study compares three learning paradigms using a common ResNet-18
backbone and the STL-10 image classification dataset:

1. **Supervised Learning from Scratch**
2. **ImageNet-Based Transfer Learning**
3. **SimCLR Self-Supervised Pretraining and Downstream Fine-Tuning**

The primary objective is to determine how different initialization
and pretraining strategies affect classification performance,
label efficiency, representation quality, generalization behavior,
and computational cost.

Rather than comparing classification accuracy alone, the project
investigates how effectively each learning strategy utilizes
limited labeled training data.

---

## 2. Research Objectives

- Evaluate the contribution of self-supervised pretraining to
  downstream image classification.

- Compare self-supervised learning with conventional supervised
  training and ImageNet-based transfer learning.

- Investigate model performance under different labeled data budgets.

- Analyze the relationship between pretraining strategies and
  downstream learning efficiency.

- Examine learned visual representations and class-level
  classification performance.

- Compare computational costs, convergence behavior, and
  generalization characteristics.

### Research Questions

- **RQ1:** How does SimCLR self-supervised pretraining affect
  downstream classification performance compared with supervised
  training from scratch?

- **RQ2:** How does locally pretrained SimCLR compare with
  externally pretrained ImageNet representations?

- **RQ3:** How does classification performance change as the
  amount of labeled training data decreases?

- **RQ4:** Which learning strategy provides the most favorable
  trade-off between classification performance, label efficiency,
  and computational cost?

- **RQ5:** How do different learning strategies influence the
  quality and separability of learned visual representations?

---

## 3. Dataset

### 3.1. STL-10 Dataset

STL-10 is a publicly available image classification dataset
designed for developing and evaluating supervised,
unsupervised, and self-supervised learning approaches.

| Property | Value |
|---|---:|
| Labeled training images | 5,000 |
| Original unlabeled images | 100,000 |
| Official test images | 8,000 |
| Number of classes | 10 |
| Image resolution | 96 x 96 |
| Color channels | RGB |
| Labeled training images per class | 500 |
| Test images per class | 800 |

Official dataset:

https://cs.stanford.edu/~acoates/stl10/

### 3.2. Dataset Classes

The dataset contains the following object categories:

- Airplane
- Bird
- Car
- Cat
- Deer
- Dog
- Horse
- Monkey
- Ship
- Truck

### 3.3. Exploratory Data Analysis

Exploratory data analysis was performed to examine:

- Class distributions
- Image dimensions
- Image characteristics
- Representative image samples
- RGB channel statistics
- Dataset balance

The calculated RGB channel statistics were:

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.446711 | 0.260341 |
| Green | 0.439810 | 0.256577 |
| Blue | 0.406646 | 0.271267 |

These statistics were recorded for exploratory analysis.

For methodological consistency, fixed ImageNet normalization
statistics are used across all learning approaches.

### 3.4. Data Leakage Prevention

A SHA-256-based exact-image duplicate and overlap audit
was conducted before model training.

The unlabeled dataset was examined for:

- Internal duplicate images
- Exact overlap with labeled training images
- Exact overlap with official test images

| Audit Result | Count |
|---|---:|
| Original unlabeled images | 100,000 |
| Unique unlabeled images | 99,576 |
| Redundant unlabeled entries | 424 |
| Unique train-unlabeled overlaps | 4,666 |
| Unique test-unlabeled overlaps | 7,463 |
| Total excluded unlabeled entries | 12,553 |
| Final clean unlabeled images | 87,447 |

Duplicate entries and exact overlaps were removed from
the self-supervised pretraining pool.

The resulting clean unlabeled dataset contains 87,447 images.

Independent verification confirmed that the resulting
training, validation, test, and cleaned unlabeled partitions
contain no detected exact-image overlap between partitions.

The audit addresses exact-image duplication.
Near-duplicate images and potential overlap with external
ImageNet pretraining data are not ruled out.

### 3.5. Dataset Partitions

A reproducible stratified split was created using seed 42.

| Partition | Number of Images |
|---|---:|
| Labeled training | 4,000 |
| Validation | 1,000 |
| Official test | 8,000 |
| Clean unlabeled pretraining | 87,447 |

The validation partition is used for model selection.

The official test partition was reserved for final performance evaluation and was not used during model training or hyperparameter selection. Its images were used for the exact-overlap audit described above.

### 3.6. Labeled Data Budgets

Nested labeled training subsets were generated to investigate
label-efficient visual recognition.

| Label Fraction | Training Images |
|---:|---:|
| 10% | 400 |
| 25% | 1,000 |
| 50% | 2,000 |
| 100% | 4,000 |

All learning approaches use the same predefined subsets.

Smaller training subsets are contained within larger subsets,
ensuring a controlled comparison across labeled data budgets.

The custom training-validation split differs from the
standard STL-10 predefined training folds.

---

## 4. Methodology

### 4.1. Common Backbone

All downstream classification experiments use ResNet-18.

| Property | Value |
|---|---|
| Architecture | ResNet-18 |
| Input resolution | 96 x 96 |
| Encoder feature dimension | 512 |
| Classification output | 10 classes |
| Encoder parameters | 11,176,512 |
| Classification head parameters | 5,130 |
| Total downstream parameters | 11,181,642 |

Using a common downstream architecture reduces architectural
differences between the compared learning approaches.

### 4.2. Method A: Supervised Learning from Scratch

The ResNet-18 model is initialized with random weights.

All model parameters are optimized using labeled
STL-10 training images and cross-entropy loss.

Pipeline:

    Random Initialization
            |
            v
    ResNet-18 Classifier
            |
            v
    Supervised Training
            |
            v
    STL-10 Classification

This method serves as the primary supervised baseline.

### 4.3. Method B: ImageNet Transfer Learning

The ResNet-18 encoder is initialized using ImageNet-pretrained
weights provided by Torchvision.

Pretrained weight configuration:

    ResNet18_Weights.IMAGENET1K_V1

The original classification layer is replaced with a new
10-class classification head.

All encoder and classifier parameters remain trainable
during downstream fine-tuning.

Pipeline:

    ImageNet Pretrained Weights
            |
            v
    ResNet-18 Encoder
            |
            v
    New Classification Head
            |
            v
    Full Fine-Tuning
            |
            v
    STL-10 Classification

### 4.4. Method C: SimCLR Self-Supervised Learning

A ResNet-18-based SimCLR framework is implemented for
contrastive self-supervised representation learning.

The encoder is initialized randomly and pretrained using
the cleaned unlabeled STL-10 dataset.

No class labels or externally pretrained weights are used
during self-supervised pretraining.

Two independently augmented views are generated from each
unlabeled image.

The shared encoder extracts 512-dimensional representations,
which are subsequently transformed into 128-dimensional
contrastive embeddings using a nonlinear projection head.

Pipeline:

    Clean Unlabeled STL-10
              |
       +------+------+
       |             |
       v             v
    View 1        View 2
       |             |
       +------+------+
              |
              v
       Shared ResNet-18
              |
              v
      512-D Representation
              |
              v
       MLP Projection Head
          512-512-128
              |
              v
       NT-Xent Contrastive Loss

After pretraining, the projection head is discarded.

The final pretrained encoder is exported for downstream
classification fine-tuning.

Downstream pipeline:

    SimCLR Pretrained Encoder
              |
              v
    Remove Projection Head
              |
              v
    Add 10-Class Classification Head
              |
              v
    Full Fine-Tuning
              |
              v
    STL-10 Classification

### 4.5. Supplementary Frozen-Encoder Linear Probing

Linear probing evaluates the accessibility of class information in fixed 512-dimensional representations. Three encoder initializations are compared: randomly initialized ResNet-18, ImageNet `IMAGENET1K_V1`, and the exported epoch-50 SimCLR encoder. The random encoder is an untrained frozen control, not the supervised Scratch classifier.

All encoder parameters and Batch Normalization buffers remain fixed. The encoder is kept in evaluation mode even while the linear head is trained, and feature extraction uses no gradients. Only the new 512-to-10 linear classifier (5,130 parameters) is optimized. The classifier is reset using the same seed after encoder construction to align its initial weights across probe methods. The random encoder varies with downstream seed; the pretrained encoders are fixed.

Training uses the existing supervised augmentation and validation pipelines, with online feature extraction rather than feature caching. The supplementary comparison uses validation data only and does not alter the frozen primary official-test comparison.

---

## 5. Data Augmentation

### 5.1. Supervised Training

The supervised training pipeline uses:

- Random resized cropping
- Random horizontal flipping
- Tensor conversion
- Fixed ImageNet normalization

### 5.2. Validation and Test

Evaluation transformations are deterministic:

- Resize to the required input resolution
- Tensor conversion
- Fixed ImageNet normalization

No random augmentation is applied during validation
or final test evaluation.

### 5.3. Self-Supervised Pretraining

The SimCLR augmentation pipeline includes:

- Random resized cropping
- Random horizontal flipping
- Color jitter
- Random grayscale conversion
- Gaussian blur
- Tensor conversion
- Fixed ImageNet normalization

Two independent augmented views are generated for
each original image.

---

## 6. Experimental Configuration

### 6.1. Downstream Training Configuration

| Parameter | Scratch | ImageNet | SimCLR |
|---|---|---|---|
| Backbone | ResNet-18 | ResNet-18 | ResNet-18 |
| Initialization | Random | ImageNet | SimCLR |
| Training strategy | Full training | Full fine-tuning | Full fine-tuning |
| Maximum epochs | 50 | 50 | 50 |
| Batch size | 64 | 64 | 64 |
| Learning rate | 0.001 | 0.0001 | 0.0001 |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Optimizer | AdamW | AdamW | AdamW |
| Loss | Cross-Entropy | Cross-Entropy | Cross-Entropy |
| Scheduler | Cosine Annealing | Cosine Annealing | Cosine Annealing |
| Early stopping patience | 10 | 10 | 10 |
| Selection metric | Macro F1 | Macro F1 | Macro F1 |

All 36 downstream experiments were completed using these configurations. The minimum learning rate was 0.000001 for all three strategies.

### 6.2. SimCLR Pretraining Configuration

| Parameter | Value |
|---|---|
| Architecture | SimCLR ResNet-18 |
| Initialization | Random |
| Clean unlabeled images | 87,447 |
| Batch size | 256 |
| Augmented views per batch | 512 |
| Negative views per anchor | 510 |
| Feature dimension | 512 |
| Projection hidden dimension | 512 |
| Projection output dimension | 128 |
| Contrastive loss | NT-Xent |
| Temperature | 0.5 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.000001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine Annealing |
| Pretraining epochs | 50 |
| Seed | 42 |
| Precision | FP32 |
| Accelerator | Apple MPS |
| Checkpoint frequency | Every epoch |
| Early stopping | Disabled |

### 6.3. Experimental Reproducibility

The project uses reproducible dataset partitions,
fixed experiment configurations, controlled random seeds,
and independent checkpoint verification.

Downstream training seeds:

    42, 123, 3407

The complete experimental design consists of:

    3 learning strategies
    x 4 labeled data budgets
    x 3 training seeds
    = 36 downstream training experiments

The same pretrained SimCLR encoder was reused across all downstream experiments. Consequently, the measured variability reflects downstream training randomness, not SSL pretraining or dataset partition variability.

### 6.4. Linear Probing Configuration

| Parameter | Value |
|---|---|
| Encoder initializations | Random, ImageNet, SimCLR |
| Encoder / classifier | Frozen ResNet-18 / trainable linear head |
| Total / frozen / trainable parameters | 11,181,642 / 11,176,512 / 5,130 |
| Label budgets | 10%, 25%, 50%, 100% (400, 1,000, 2,000, 4,000 images) |
| Downstream seeds | 42, 123, 3407 |
| Maximum epochs / batch size | 50 / 64 |
| Optimizer / loss | AdamW / Cross-Entropy |
| Initial / minimum learning rate | 0.001 / 0.000001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine Annealing |
| Early stopping patience | 10 |
| Selection metric | Validation Macro F1 |
| Validation images | 1,000 |
| Device | Apple MPS |
| Encoder integrity verification | Every completed epoch |
| Official test evaluation | Disabled |
| Main probe runs | 36 (3 initializations × 4 budgets × 3 seeds) |

The 36 supplementary runs are separate from the 36 primary full-training runs. Together these comprise 72 downstream runs, excluding pilots and the single main SSL pretraining run.

---

## 7. Evaluation Metrics

The downstream classification experiments were evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-class classification performance
- Confusion matrices
- Training duration
- Weighted F1 and cross-entropy loss
- Test evaluation duration and throughput
- Training throughput

Supplementary analyses include the following (representation visualization remains planned):

- Label-efficiency curves
- Convergence behavior
- Observed train-validation accuracy gaps
- Representation visualization
- Linear probing
- Mean and standard deviation across training seeds

Self-supervised pretraining is additionally monitored using:

- NT-Xent contrastive loss
- Learning rate progression
- Images processed per second
- Optimizer step count
- Total pretraining duration

Contrastive loss is not treated as a substitute for
downstream classification performance.

---

## 8. Supervised Baseline Results

### 8.1. Pilot Experiment

A five-epoch pilot experiment was conducted to validate
the supervised training pipeline.

| Metric | Result |
|---|---:|
| Completed epochs | 5 |
| Validation accuracy | 58.40% |
| Validation Macro F1 | 0.5805 |
| Local training time | 23.59 s |

Pilot experiments are excluded from the final
comparative evaluation.

### 8.2. Full Baseline Experiment

Experiment:

    baseline_f100_seed42

| Metric | Result |
|---|---:|
| Label fraction | 100% |
| Training images | 4,000 |
| Validation images | 1,000 |
| Maximum epochs | 50 |
| Completed epochs | 50 |
| Selected epoch | 40 |
| Validation accuracy | 70.40% |
| Validation Macro F1 | 0.701940 |
| Validation Macro Precision | 0.701918 |
| Validation Macro Recall | 0.704000 |
| Selected validation loss | 1.292413 |
| Selected training accuracy | 98.50% |
| Observed train-validation gap | 28.10 pp |
| Training throughput | 1,056.06 images/s |
| Total local training time | 220.80 s |

The model achieved high training accuracy while
validation performance remained substantially lower.

This behavior indicates potential overfitting under
the current supervised training configuration.

The checkpoint corresponding to the highest validation
Macro F1-score was selected for future evaluation.

### 8.3. Baseline Checkpoint Verification

The selected checkpoint from epoch 40 was independently
reloaded and evaluated on the validation partition.

All five recorded validation metrics were reproduced
within the predefined numerical tolerances.

| Verification | Result |
|---|---|
| Validation loss | Passed |
| Accuracy | Passed |
| Macro F1 | Passed |
| Macro Precision | Passed |
| Macro Recall | Passed |
| Overall verification | 5/5 passed |

The official test partition was not evaluated during this baseline verification stage.

---

## 9. ImageNet Transfer Learning Results

### 9.1. Technical Verification

The ImageNet-pretrained model was successfully initialized
and verified on Apple MPS.

The following checks were completed:

- Pretrained initialization
- Full fine-tuning configuration
- Forward pass
- Backward pass
- Finite gradients
- Encoder weight updates
- Classification head weight updates

All 11,181,642 model parameters remain trainable.

### 9.2. Pilot Experiment

| Metric | Result |
|---|---:|
| Completed epochs | 5 |
| First epoch validation accuracy | 87.20% |
| Best validation accuracy | 90.10% |
| Best validation Macro F1 | 0.9007 |
| Total local training time | 22.54 s |

Under the same five-epoch downstream training budget,
ImageNet fine-tuning achieved substantially higher
validation performance than training from scratch.

### 9.3. Full ImageNet Fine-Tuning

Experiment:

    transfer_f100_seed42

| Metric | Result |
|---|---:|
| Label fraction | 100% |
| Training images | 4,000 |
| Validation images | 1,000 |
| Maximum epochs | 50 |
| Completed epochs | 27 |
| Selected epoch | 17 |
| Early stopping | Yes |
| Validation accuracy | 90.30% |
| Validation Macro F1 | 0.902857 |
| Validation Macro Precision | 0.903504 |
| Validation Macro Recall | 0.903000 |
| Selected validation loss | 0.362573 |
| Minimum validation loss | 0.3323 |
| Selected training accuracy | 99.45% |
| Observed train-validation gap | 9.15 pp |
| Training throughput | 1,055.70 images/s |
| Total local training time | 118.33 s |

Early stopping was triggered after ten consecutive
epochs without improvement in validation Macro F1.

The model from epoch 17 was selected for evaluation.

### 9.4. ImageNet Checkpoint Verification

The selected checkpoint was independently reloaded.

All five recorded validation metrics were reproduced
within the predefined numerical tolerances.

The initialization metadata and early stopping metadata
were also verified.

| Verification | Result |
|---|---|
| Initialization metadata | Passed |
| Early stopping metadata | Passed |
| Validation loss | Passed |
| Accuracy | Passed |
| Macro F1 | Passed |
| Macro Precision | Passed |
| Macro Recall | Passed |
| Metric verification | 5/5 passed |

---

## 10. SimCLR Implementation and Verification

### 10.1. Model Architecture

The implemented SimCLR model contains:

- A randomly initialized ResNet-18 encoder
- A nonlinear projection head
- Batch normalization
- ReLU activation
- A 128-dimensional contrastive embedding

| Component | Parameters |
|---|---:|
| ResNet-18 encoder | 11,176,512 |
| Projection head | 328,832 |
| Total trainable parameters | 11,505,344 |

### 10.2. Contrastive Learning Verification

The NT-Xent loss implementation was verified through
automated mathematical and numerical tests.

The tests cover:

- Scalar and finite loss computation
- Uniform-similarity theoretical reference loss
- Positive-pair alignment behavior
- Loss symmetry
- Finite gradients
- Invalid temperature handling
- Invalid input shapes
- Invalid batch sizes

### 10.3. MPS Smoke Test

The SimCLR model was successfully tested using
real unlabeled STL-10 images on Apple MPS.

| Verification | Result |
|---|---|
| Clean dataset verification | Passed |
| Independent augmented views | Passed |
| Unlabeled targets | Passed |
| Forward pass | Passed |
| Contrastive loss | Passed |
| Backward pass | Passed |
| Finite gradients | Passed |
| Encoder weight update | Passed |
| Projection head update | Passed |

At batch size 128:

| Metric | Value |
|---|---:|
| Initial contrastive loss | 5.548756 |
| Uniform-similarity reference | 5.541264 |
| Encoder output shape | 256 x 512 |
| Projection output shape | 256 x 128 |
| Similarity matrix | 256 x 256 |

---

## 11. SimCLR Computational Benchmark

Three batch sizes were evaluated using five warm-up steps
and 50 measured training steps.

| Batch Size | Step Time (s) | Images/s | Epoch (min) | Estimated 50 Epochs (h) |
|---:|---:|---:|---:|---:|
| 64 | 0.2214 | 289.05 | 5.04 | 4.20 |
| 128 | 0.4638 | 275.98 | 5.28 | 4.40 |
| 256 | 0.8974 | 285.27 | 5.10 | 4.25 |

Batch size 256 was selected because it provides
510 negative views per anchor while maintaining
throughput comparable to smaller batch sizes.

The benchmark establishes computational feasibility
rather than optimal downstream representation quality.

---

## 12. SSL Checkpoint and Resume Infrastructure

A dedicated checkpoint management module was implemented
for long-running self-supervised pretraining experiments.

The checkpoint mechanism preserves:

- Model parameters and buffers
- Optimizer state
- Learning rate scheduler state
- Completed epoch
- Experiment configuration
- Training history
- Minimum observed contrastive loss
- Cumulative training duration

Checkpoint files are written using a temporary file
followed by replacement of the target checkpoint.

The system supports resuming training from the last
successfully completed epoch.

### 12.1. Pilot Resume Verification

A two-epoch SimCLR pilot experiment was conducted.

Training was deliberately paused after the first epoch
and resumed from the saved checkpoint.

Experiment:

    pilot_simclr_b256_e2_seed42

| Metric | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Contrastive loss | 5.388356 | 5.058876 |
| Learning rate | 0.00100000 | 0.00050050 |
| Training throughput | 307.82 | 257.99 |
| Duration (s) | 283.59 | 338.36 |

Total recorded training time:

    621.96 seconds

The learning rate scheduler resumed at the expected value.

Training history and cumulative duration were preserved,
and the final encoder checkpoint was successfully exported.

The pilot verified operational checkpoint recovery
on Apple MPS.

Bitwise equivalence between uninterrupted and resumed
MPS training has not been established.

---

## 13. Full SimCLR Self-Supervised Pretraining

The main SimCLR pretraining experiment was conducted
using the complete cleaned unlabeled STL-10 partition.

Experiment:

    simclr_b256_e50_seed42

The model was initialized randomly and trained for
50 epochs without class labels.

### 13.1. Pretraining Results

| Metric | Result |
|---|---:|
| Completed epochs | 50/50 |
| Best loss epoch | 50 |
| First epoch mean contrastive loss | 5.388356 |
| Final contrastive loss | 4.614520 |
| Absolute loss reduction | 0.773836 |
| Relative loss reduction | 14.36% |
| Clean unlabeled dataset size | 87,447 |
| Processed images per epoch | 87,296 |
| Optimizer steps per epoch | 341 |
| Total optimizer steps | 17,050 |
| Total image presentations | 4,364,800 |
| Total augmented view presentations | 8,729,600 |
| Trainable parameters | 11,505,344 |
| Total recorded training time | 19,978.10 s |
| Approximate training duration | 5.55 hours |
| Effective training throughput | 218.48 images/s |
| Final encoder exported | Yes |

Because drop_last=True is used, 151 samples are omitted
from each epoch.

The shuffled sampling order allows the omitted samples
to vary between epochs.

### 13.2. Contrastive Loss Progression

| Epoch | Contrastive Loss |
|---:|---:|
| 1 | 5.388356 |
| 5 | 4.878635 |
| 10 | 4.779640 |
| 20 | 4.701596 |
| 25 | 4.674984 |
| 30 | 4.655617 |
| 40 | 4.625606 |
| 50 | 4.614520 |

The contrastive loss decreased throughout pretraining,
with minor fluctuations during the final epochs.

The largest improvements were observed during the
early training stages, followed by a gradual
convergence trend.

Approximately 79% of the observed loss reduction
occurred within the first ten epochs.

However, contrastive loss reduction alone does not
establish downstream representation quality.

The pretrained encoder was subsequently evaluated using downstream classification, label-efficiency experiments and frozen-encoder linear probing. Additional t-SNE representation visualization remains planned.

### 13.3. Computational Performance

The complete SimCLR experiment required approximately
5.55 hours of recorded training time on Apple MPS.

| Measurement | Value |
|---|---:|
| Benchmark-based estimate | 4.25 hours |
| Pilot-based estimate | 4.32 hours |
| Recorded pretraining duration | 5.55 hours |
| Mean recorded epoch duration | 399.56 s |
| Maximum epoch throughput | 315.52 images/s |
| Minimum epoch throughput | 96.72 images/s |

Training throughput fluctuated significantly during
some later epochs.

The underlying cause was not established through
hardware telemetry.

Recorded training time excludes some checkpoint,
initialization, and output-generation overhead.

### 13.4. Checkpoint Artifacts

The following model artifacts were generated:

    checkpoints/simclr_b256_e50_seed42/
        best.pt
        last.pt
        encoder_final.pt

The final encoder checkpoint was used for all SimCLR downstream fine-tuning experiments.

Independent verification of the full SimCLR
checkpoint and exported encoder was completed
successfully, with all 10 verification checks passing.


### 13.5. SimCLR Checkpoint Verification

The completed 50-epoch SimCLR checkpoint and
exported encoder were independently verified.

| Verification | Result |
|---|---|
| Experiment metadata | Passed |
| Checkpoint epoch verification | Passed |
| Configuration consistency | Passed |
| Training history verification | Passed |
| Best/final model consistency | Passed |
| Encoder weight verification | Passed |
| Finite encoder parameters | Passed |
| Encoder forward pass | Passed |
| Feature consistency | Passed |
| Non-identical random initialization | Passed |
| Overall verification | 10/10 passed |

| Encoder Property | Value |
|---|---:|
| Checkpoint epoch | 50 |
| Encoder parameters | 11,176,512 |
| Feature dimension | 512 |
| Verification output shape | 8 x 512 |
| Maximum observed feature difference | 0.00000000 |

The exported encoder reproduced the representations
of the original SimCLR encoder on the verification
inputs within the predefined numerical tolerances.

The verified encoder was subsequently integrated into downstream classification fine-tuning.

The official test dataset was not evaluated during SSL pretraining verification.


### 13.6. Downstream Encoder Weight Transfer

The exported epoch-50 SimCLR encoder was loaded into a ResNet-18 classifier with a newly initialized 10-class classification head. Encoder tensors and buffers were verified against the exported checkpoint; the new head was preserved. All 11,181,642 downstream parameters remained trainable.

The integration validates architecture, method, feature dimension, checkpoint epoch, state-dictionary keys and finite weights. Nine SSL transfer unit tests passed.

### 13.7. Fine-Tuning Smoke Test

| Verification | Result |
|---|---:|
| Encoder feature difference | 0.0 |
| Classification output shape | 64 x 10 |
| Initial loss | 2.492171 |
| Finite gradients | Passed |
| Encoder and classification head updates | Passed |
| Device | MPS |

### 13.8. Fine-Tuning Pilot

| Metric | Result |
|---|---:|
| Completed epochs | 5 |
| Validation accuracy | 70.30% |
| Validation Macro F1 | 0.7005 |
| Downstream training duration | 22.33 s |

The pilot verified the shared supervised runner and is excluded from the main comparison. Its scheduler horizon differs from the full experiment.

### 13.9. Full SimCLR Downstream Fine-Tuning

The verified SimCLR encoder was fully fine-tuned
using the 100% labeled training subset and seed 42.

Experiment:

    simclr_finetune_f100_seed42

The downstream classifier was initialized using
the final encoder from the completed 50-epoch
SimCLR self-supervised pretraining experiment.

All encoder and classification head parameters
remained trainable.

#### Full Fine-Tuning Results

| Metric | Result |
|---|---:|
| Label fraction | 100% |
| Training images | 4,000 |
| Validation images | 1,000 |
| Maximum epochs | 50 |
| Completed epochs | 50 |
| Selected epoch | 44 |
| Early stopping | No |
| Validation accuracy | 78.50% |
| Validation Macro F1 | 0.7846 |
| Selected validation loss | 0.7640 |
| Selected training accuracy | 97.42% |
| Selected training loss | 0.0891 |
| Minimum validation loss | 0.6698 |
| Minimum validation loss epoch | 14 |
| Observed train-validation accuracy gap | 18.92 pp |
| Mean training epoch duration | 3.71 s |
| Training throughput | 1,077.14 images/s |
| Total downstream training time | 216.00 s |
| Trainable parameters | 11,181,642 |

#### Training Progression

| Epoch | Training Accuracy | Validation Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 1 | 44.65% | 60.80% | 0.5940 |
| 5 | 77.00% | 72.00% | 0.7156 |
| 10 | 84.38% | 73.80% | 0.7332 |
| 20 | 93.40% | 78.10% | 0.7787 |
| 30 | 95.67% | 78.10% | 0.7797 |
| 40 | 96.83% | 78.50% | 0.7838 |
| 44 | 97.42% | 78.50% | 0.7846 |
| 50 | 97.32% | 78.10% | 0.7812 |

The checkpoint corresponding to epoch 44 was
selected according to the highest validation
Macro F1-score.

Early stopping was not triggered because the
maximum epoch budget was reached before ten
consecutive epochs without improvement.

#### Learning Behavior

The model demonstrated rapid improvement during
the early stages of downstream fine-tuning,
followed by gradual convergence.

Validation loss reached its minimum at epoch 14
and subsequently showed an increasing trend,
while training loss continued to decrease.

This behavior indicates potential overfitting,
although validation Macro F1 continued to improve.

Compared with supervised training from scratch,
SimCLR improved validation accuracy by 8.10
percentage points and reduced the observed
train-validation accuracy gap.

These findings provide preliminary evidence
that locally learned self-supervised
representations can improve downstream
classification performance.

However, the results are based on a single
downstream training seed and the validation
partition.

The selected checkpoint was subsequently independently verified.

### 13.10. Downstream Checkpoint Verification

| Metric | Reproduced validation value |
|---|---:|
| Loss | 0.763951 |
| Accuracy | 0.785000 |
| Macro F1 | 0.784606 |
| Macro Precision | 0.787454 |
| Macro Recall | 0.785000 |

All five metrics passed the predefined tolerances. Metadata, initialization, epoch selection and early stopping checks also passed. The official test set was not evaluated during this verification stage.


---

## 14. Comparative Validation and Official Test Results

### 14.1. Validation Performance

All three primary learning strategies have
completed their first full downstream experiment
using the 100% labeled training subset and seed 42.

| Metric | Scratch | ImageNet | SimCLR |
|---|---:|---:|---:|
| Validation accuracy | 70.40% | 90.30% | 78.50% |
| Macro F1 | 0.701940 | 0.902857 | 0.7846 |
| Macro Precision | 0.701918 | 0.903504 | 0.787454 |
| Macro Recall | 0.704000 | 0.903000 | 0.785000 |
| Validation loss | 1.292413 | 0.362573 | 0.7640 |
| Selected epoch | 40 | 17 | 44 |
| Completed downstream epochs | 50 | 27 | 50 |
| Early stopping | No | Yes | No |
| Selected training accuracy | 98.50% | 99.45% | 97.42% |
| Observed train-validation gap | 28.10 pp | 9.15 pp | 18.92 pp |
| Local downstream training time | 220.80 s | 118.33 s | 216.00 s |

### Comparative Observations

ImageNet fine-tuning achieved the highest
validation accuracy and Macro F1-score
under the current experimental configuration.

SimCLR self-supervised pretraining improved
validation accuracy by 8.10 percentage points
compared with supervised training from scratch.

This corresponds to a relative accuracy
improvement of approximately 11.51%.

SimCLR also reduced the observed train-validation
accuracy gap from 28.10 to 18.92 percentage points.

ImageNet fine-tuning exceeded SimCLR by
11.80 percentage points in validation accuracy.

The results suggest that locally learned
self-supervised representations provide
a useful initialization for downstream
classification, even without class labels
during pretraining.

However, ImageNet and SimCLR differ in their
pretraining data sources, dataset sizes, and
learning objectives.

The scratch model also uses a different
downstream learning rate.

Consequently, the results represent a comparison
of complete learning strategies rather than
an isolated causal comparison of pretraining
objectives.

These single-seed findings are historical preliminary results; the completed multi-seed and official test comparisons are reported below.


### 14.2. Computational Cost Comparison

| Method | Local Pretraining | Downstream Training | Total Recorded Local Training |
|---|---:|---:|---:|
| Scratch | Not applicable | 220.80 s | 220.80 s |
| ImageNet | External | 118.33 s | 118.33 s |
| SimCLR | 19,978.10 s | 216.00 s | 20,194.10 s |

The original external ImageNet pretraining cost
is excluded from the local computational comparison.

SimCLR required approximately 5.55 hours of
local self-supervised pretraining, followed
by 216 seconds of downstream fine-tuning.

The pretrained SimCLR encoder was reused across all 12 primary SimCLR fine-tuning experiments and all 12 supplementary SimCLR linear probes, avoiding repeated self-supervised pretraining.

Pretraining and downstream training costs are
reported separately to support a transparent
comparison of computational requirements.


### 14.3. Label Efficiency Experiment Matrix

All 36 downstream runs were completed: three strategies, four nested label budgets and three seeds (42, 123, 3407). Pilot runs are excluded.

Seed 42 validation accuracy (%):

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | 46.00 | 55.00 | 62.20 | 70.40 |
| ImageNet | 78.80 | 85.80 | 88.50 | 90.30 |
| SimCLR | 66.60 | 70.00 | 75.20 | 78.50 |

### 14.4. Multi-Seed Validation Results

All values are mean ± sample standard deviation (n = 3, ddof = 1). Accuracy is expressed in percent and its SD in percentage points (pp).

**Validation accuracy (%)**

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | 46.43 ± 0.59 | 53.07 ± 2.32 | 61.73 ± 0.99 | 70.53 ± 0.23 |
| ImageNet | 79.73 ± 0.86 | 86.30 ± 0.44 | 88.57 ± 0.50 | 90.70 ± 0.46 |
| SimCLR | 65.97 ± 0.55 | 69.60 ± 0.53 | 75.20 ± 0.70 | 78.07 ± 0.45 |

**Validation Macro F1**

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | 0.4597 ± 0.0055 | 0.5251 ± 0.0255 | 0.6156 ± 0.0096 | 0.7039 ± 0.0029 |
| ImageNet | 0.7946 ± 0.0080 | 0.8629 ± 0.0045 | 0.8853 ± 0.0051 | 0.9067 ± 0.0046 |
| SimCLR | 0.6563 ± 0.0065 | 0.6949 ± 0.0052 | 0.7516 ± 0.0075 | 0.7802 ± 0.0044 |

**Downstream training time (seconds)**

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | 49.00 ± 2.17 | 61.34 ± 22.95 | 100.07 ± 24.86 | 193.20 ± 24.45 |
| ImageNet | 37.35 ± 8.87 | 34.43 ± 2.98 | 78.98 ± 22.09 | 100.66 ± 16.40 |
| SimCLR | 40.64 ± 2.09 | 41.13 ± 7.79 | 102.11 ± 7.07 | 191.09 ± 23.15 |

### 14.5. Paired Validation Performance

Accuracy gains over Scratch (pp), paired by downstream seed:

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | Reference | Reference | Reference | Reference |
| ImageNet | 33.30 ± 0.46 | 33.23 ± 2.68 | 26.83 ± 0.61 | 20.17 ± 0.25 |
| SimCLR | 19.53 ± 1.05 | 16.53 ± 1.79 | 13.47 ± 0.45 | 7.53 ± 0.49 |

Both pretrained strategies exceeded Scratch in all 12 matched comparisons per strategy. The mean SimCLR advantage increased monotonically from 7.53 pp at 100% labels to 19.53 pp at 10% labels. SimCLR with 1,000 labels approached full-data Scratch (69.60% versus 70.53%); with 2,000 labels it exceeded that reference (75.20%). These are descriptive comparisons, not equivalence or significance tests.

### 14.6. Automated Aggregation and Checkpoint Verification

| Verification item | Result |
|---|---:|
| Completed downstream runs | 36/36 |
| Aggregated configurations | 12/12 |
| Paired method comparisons | 8/8 |
| Aggregation artifacts | 6/6 |
| Independently restored checkpoints | 36/36 |
| Validation metric comparisons | 216/216 |
| Failed checkpoint verifications | 0 |
| Validation images per checkpoint | 1,000 |
| Verification duration | 26.78 s |

The aggregation pipeline checked metadata, protocol consistency, training histories and validation Macro F1 checkpoint selection. It handled the legacy baseline missing initialization field and early-stopping reporting issue without modifying original records. The verification pipeline restored each selected classifier and reproduced six validation metrics within numerical tolerances (loss: 1e-4; classification metrics: 1e-6). This establishes checkpoint-level metric reproducibility, not bitwise training reproducibility.

Artifacts under `results/metrics/label_efficiency/`:

- `all_runs.csv`, `all_runs.json`
- `aggregated_results.csv`, `aggregated_results.json`
- `method_comparison.csv`
- `aggregation_report.json`
- `checkpoint_verification_report.json`

### 14.7. Validation Visualization

Ten figures were generated from the verified validation records, each exported as 300-DPI PNG and PDF (20 figure files). Manual visual inspection remains pending.

| Figure | File stem |
|---|---|
| Accuracy curve | `01_label_efficiency_accuracy` |
| Macro F1 curve | `02_label_efficiency_macro_f1` |
| Paired accuracy gains | `03_accuracy_gain_over_scratch` |
| Accuracy retention | `04_accuracy_retention` |
| Seed variability | `05_seed_variability` |
| Training duration | `06_downstream_training_time` |
| Selected checkpoint epoch | `07_convergence_analysis` |
| Accuracy heatmap | `08_accuracy_heatmap` |
| Reduced-label comparison | `09_reduced_label_vs_full_baseline` |
| Accuracy versus downstream cost | `10_accuracy_vs_downstream_cost` |

Location: `results/figures/label_efficiency/` (including `visualization_report.json`). Error bars represent sample SD, not confidence intervals.

### 14.8. Official Test Evaluation

All 36 validation-selected `best.pt` classifiers were evaluated on the official STL-10 test partition without retraining, checkpoint modification or test-driven selection.

| Protocol item | Value |
|---|---|
| Unique test images | 8,000 |
| Classes / images per class | 10 / 800 |
| Batch size / batches per model | 64 / 125 |
| Sampling | Sequential, no dropped samples |
| Transform | Resize 96 x 96, ToTensor, ImageNet normalization |
| Random augmentation / gradients | Disabled / disabled |
| Device | Apple MPS |
| Evaluated models | 36/36 |
| Total image evaluations | 288,000 |
| Evaluation duration | 108.45 s |

The test loader, class ordering and deterministic transforms were verified before evaluation. The official test images had previously been used for exact-overlap auditing, not model performance selection. Predictions and ground-truth class IDs were saved separately for each run.

### 14.9. Official Test Result Aggregation

| Verification item | Result |
|---|---:|
| Validated test runs | 36/36 |
| Aggregated configurations | 12/12 |
| Prediction metric checks | 180/180 |
| Confusion matrix checks | 36/36 |
| Per-class metric checks | 1,440/1,440 |
| Per-class records | 120 |
| Aggregated confusion matrices | 12 |
| Paired method comparisons | 8 |
| Reduced-label comparisons | 8 |
| Generated aggregation files | 9/9 |

Classification metrics, per-class metrics and confusion matrices were recomputed from saved predictions without rerunning models. Cross-entropy loss was retained from the original evaluation because class IDs alone cannot reconstruct it. All runs used matching target order. Each pooled confusion matrix contains 24,000 predictions on the same 8,000 images across three seeds, not 24,000 independent images.

**Official test accuracy (%) — mean ± sample SD**

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | 42.55 ± 0.78 | 51.22 ± 1.90 | 60.93 ± 2.03 | 69.72 ± 1.47 |
| ImageNet | 79.55 ± 0.55 | 84.55 ± 0.75 | 87.54 ± 0.51 | 89.41 ± 0.23 |
| SimCLR | 64.42 ± 1.09 | 69.43 ± 0.60 | 74.25 ± 0.35 | 78.06 ± 0.17 |

**Official test Macro F1 — mean ± sample SD**

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | 0.4201 ± 0.0083 | 0.5069 ± 0.0210 | 0.6077 ± 0.0202 | 0.6958 ± 0.0146 |
| ImageNet | 0.7927 ± 0.0059 | 0.8449 ± 0.0078 | 0.8744 ± 0.0054 | 0.8939 ± 0.0022 |
| SimCLR | 0.6382 ± 0.0104 | 0.6911 ± 0.0068 | 0.7421 ± 0.0038 | 0.7807 ± 0.0013 |

### 14.10. Paired Test Performance and Label Efficiency

Accuracy gains over Scratch (pp), paired by downstream seed:

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | Reference | Reference | Reference | Reference |
| ImageNet | 37.00 ± 1.04 | 33.34 ± 1.22 | 26.61 ± 1.71 | 19.70 ± 1.60 |
| SimCLR | 21.87 ± 1.75 | 18.22 ± 1.69 | 13.31 ± 1.78 | 8.35 ± 1.30 |

All 12 matched comparisons per pretrained strategy yielded positive accuracy gains. SimCLR's mean advantage grew monotonically as labels decreased, from 8.35 pp to 21.87 pp. ImageNet achieved the highest mean accuracy and Macro F1 at all four budgets.

**Paired Macro F1 gains over Scratch (mean)**

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | Reference | Reference | Reference | Reference |
| ImageNet | 0.372605 | 0.337948 | 0.266690 | 0.198016 |
| SimCLR | 0.218192 | 0.184188 | 0.134417 | 0.084809 |

**Reduced-label performance versus full-data Scratch**

| Configuration | Labeled images | Mean test accuracy | Paired gain (pp) | Positive gains |
|---|---:|---:|---:|---:|
| Scratch 100% | 4,000 | 69.72% | Reference | — |
| SimCLR 10% | 400 | 64.42% | -5.29 ± 2.42 | 0/3 |
| SimCLR 25% | 1,000 | 69.43% | -0.28 ± 0.93 | 1/3 |
| SimCLR 50% | 2,000 | 74.25% | +4.53 ± 1.18 | 3/3 |
| SimCLR 100% | 4,000 | 78.06% | +8.35 ± 1.30 | 3/3 |
| ImageNet 10% | 400 | 79.55% | +9.84 ± 2.02 | 3/3 |
| ImageNet 25% | 1,000 | 84.55% | +14.84 ± 1.77 | 3/3 |
| ImageNet 50% | 2,000 | 87.54% | +17.82 ± 1.27 | 3/3 |
| ImageNet 100% | 4,000 | 89.41% | +19.70 ± 1.60 | 3/3 |

SimCLR approached the full-data supervised mean with 75% fewer labeled images and exceeded it at 50% labels across all three seeds. The former is not a statistical equivalence claim. The comparison concerns labeled data efficiency: SimCLR also used 87,447 unlabeled pretraining images. Paired gains are calculated before rounding; they may differ by 0.01 pp from differences between displayed means.

Reducing the label budget from 100% to 10% decreased mean test accuracy by 27.17 pp for Scratch, 13.64 pp for SimCLR and 9.86 pp for ImageNet (rounded means). SimCLR reduced the observed degradation relative to Scratch by approximately 49.8%.

### 14.11. Validation-Test Comparison

Gap = test accuracy minus validation accuracy (pp), computed per seed and summarized as mean ± sample SD.

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Scratch | -3.88 ± 0.33 | -1.85 ± 0.56 | -0.80 ± 1.24 | -0.82 ± 1.50 |
| ImageNet | -0.18 ± 0.66 | -1.75 ± 1.00 | -1.03 ± 0.11 | -1.29 ± 0.24 |
| SimCLR | -1.54 ± 1.37 | -0.17 ± 0.54 | -0.95 ± 0.80 | Approximately 0.00 ± 0.28 |

The validation ranking and label-efficiency trends were preserved on the official test set. Full-data SimCLR showed nearly identical mean validation and test accuracy and a test SD of 0.17 pp. Validation-test differences are not direct measurements of overfitting.

### 14.12. Test Artifacts and Computational Cost

Original test results are stored in `results/metrics/official_test/`, with per-run `test_results.json` and `predictions.json`, `all_test_results.json` and `test_evaluation_report.json`.

The nine verified non-empty aggregation artifacts are stored in `results/metrics/official_test/aggregated/`:

- `all_test_runs.csv`, `all_test_runs.json`
- `aggregated_test_results.csv`, `aggregated_test_results.json`
- `test_method_comparison.csv`
- `reduced_label_comparison.csv`
- `per_class_results.csv`
- `aggregated_confusion_matrices.json`
- `test_aggregation_report.json`

| Recorded local training component | Duration |
|---|---:|
| One main SimCLR pretraining run | 19,978.10 s |
| All 36 downstream runs | 3,089.96 s |
| Combined main training duration | 23,068.06 s (approximately 6.41 h) |

Pilot runs, development overhead and external ImageNet pretraining are excluded. Test evaluation time is not a pure inference latency benchmark. Test figures and class-level interpretation have been completed. A final computational cost analysis and dedicated inference benchmark remain pending.


### 14.13. Official Test Visualization
Ten publication-oriented figures were generated
using the verified official test results from
36 downstream experiments.

| Figure | Description |
|---|---|
| 01 | Test accuracy label-efficiency curves |
| 02 | Test Macro F1 label-efficiency curves |
| 03 | Test accuracy gain over Scratch |
| 04 | Full-data accuracy retention |
| 05 | Downstream seed variability |
| 06 | Validation versus test accuracy |
| 07 | Validation-test accuracy gap |
| 08 | Test accuracy heatmap |
| 09 | Reduced-label performance comparison |
| 10 | Test accuracy versus downstream training cost |

All figures were exported in PNG and PDF formats.

| Verification Item | Result |
|---|---:|
| Data consistency checks | 5/5 passed |
| Generated figures | 10/10 |
| PNG files | 10/10 |
| PDF files | 10/10 |
| PNG resolution | 300 DPI |
| Output file verification | 21/21 |
| Manual visual inspection | Passed |
| Model retraining | No |
| Model reevaluation | No |

Error bars represent one sample standard deviation
across three downstream training seeds rather than
statistical confidence intervals.

The computational cost visualization includes
downstream training time only. Pretraining costs
are analyzed separately.

Visualization artifacts are stored under:

    results/figures/official_test/

Visualization report:

    results/figures/official_test/test_visualization_report.json

Reproduction command:

    python -m scripts.plot_test_results

The manual visual inspection was performed by the project author. The generated JSON report still records the original pending inspection status.

### 14.14. Class-Level Performance and Confusion Matrix Analysis

Class-level analysis used the verified official test predictions from all 36 downstream experiments. No additional model training or inference was performed.

#### Analysis Verification

| Verification item | Result |
|---|---:|
| Data consistency checks | 7/7 |
| Verified per-class records | 120/120 |
| Verified confusion matrices | 12/12 |
| Matrix accuracy checks | 12/12 |
| Class recall consistency checks | 120/120 |
| Macro metric consistency checks | 36/36 |
| Class gain records | 80 |
| Class ranking records | 120 |
| Misclassification records | 60 |
| Class retention records | 90 |
| Generated figures | 10/10 |
| Generated figure files | 20/20 |
| Total output artifacts | 25/25 non-empty |
| Manual visual inspection | Passed (project author) |

#### Class-Level Benefits of Pretraining

Both ImageNet transfer learning and SimCLR improved mean class F1 relative to Scratch in all 40 class-budget comparisons per method (10/10 classes at each of the four label budgets).

| Label budget | SimCLR highest gain | SimCLR lowest gain | ImageNet highest gain | ImageNet lowest gain |
|---|---|---|---|---|
| 10% | Ship: +26.87 pp | Dog: +14.53 pp | Bird: +54.38 pp | Airplane: +25.84 pp |
| 25% | Truck: +22.50 pp | Cat: +14.85 pp | Bird: +46.86 pp | Airplane: +21.42 pp |
| 50% | Truck: +17.74 pp | Airplane: +9.71 pp | Dog: +39.19 pp | Airplane: +14.64 pp |
| 100% | Dog: +11.57 pp | Airplane: +6.38 pp | Dog: +29.10 pp | Ship: +10.06 pp |

Class-level F1 gains are differences between three-seed mean metrics, multiplied by 100. At 10% labels, SimCLR improved every class by 14.53–26.87 pp. The benefits were broadly distributed rather than restricted to a subset of categories. These descriptive findings do not establish statistical significance or improvement in every individual seed.

#### Highest and Lowest Performing Classes

| Label budget | Method | Highest mean F1 | Lowest mean F1 |
|---|---|---|---|
| 10% | Scratch | Airplane: 0.6039 | Dog: 0.2329 |
| 10% | ImageNet | Car: 0.8889 | Dog: 0.6327 |
| 10% | SimCLR | Car: 0.8401 | Dog: 0.3782 |
| 100% | Scratch | Ship: 0.8336 | Dog: 0.5175 |
| 100% | ImageNet | Car: 0.9390 | Dog: 0.8085 |
| 100% | SimCLR | Ship: 0.9037 | Cat: 0.6297 |

The dog category had the lowest mean F1 for all three strategies at 10% labels. Animal categories remained prominent among challenging classes.

#### Misclassification Analysis

The three most frequent directed classification errors for each method at 10% and 100% labels are reported below. Rates are relative to true-class support pooled across seeds.

| Labels | Method | True class | Predicted class | Rate | Count |
|---|---|---|---|---:|---:|
| 10% | Scratch | Car | Truck | 24.54% | 589 |
| 10% | Scratch | Truck | Car | 22.25% | 534 |
| 10% | Scratch | Ship | Truck | 19.00% | 456 |
| 10% | ImageNet | Dog | Horse | 18.71% | 449 |
| 10% | ImageNet | Cat | Deer | 11.12% | 267 |
| 10% | ImageNet | Dog | Cat | 11.00% | 264 |
| 10% | SimCLR | Dog | Horse | 22.04% | 529 |
| 10% | SimCLR | Bird | Monkey | 14.71% | 353 |
| 10% | SimCLR | Deer | Horse | 14.67% | 352 |
| 100% | Scratch | Car | Truck | 13.00% | 312 |
| 100% | Scratch | Dog | Horse | 12.71% | 305 |
| 100% | Scratch | Cat | Dog | 11.58% | 278 |
| 100% | ImageNet | Dog | Cat | 7.58% | 182 |
| 100% | ImageNet | Dog | Horse | 6.92% | 166 |
| 100% | ImageNet | Cat | Dog | 5.96% | 143 |
| 100% | SimCLR | Dog | Cat | 13.96% | 335 |
| 100% | SimCLR | Cat | Bird | 11.79% | 283 |
| 100% | SimCLR | Monkey | Cat | 11.29% | 271 |

Vehicle-related confusion was prominent in the supervised baseline, particularly at 10% labels. Animal-related confusion dominated the most frequent errors of the pretrained models at both reported budgets. These observations characterize error patterns, not their underlying causes.

#### Confusion Matrix and Retention Methodology

Confusion matrices were summed across three downstream seeds and normalized by true-class support. Each configuration contains 24,000 predictions on the same 8,000 unique test images, with 800 images per class per seed and 2,400 predictions per true class across seeds. These repeated predictions are not independent observations. Because class support is equal across seeds, the normalized diagonal agrees with mean class recall. Class-level F1 retention is the ratio of reduced-budget mean F1 to full-budget mean F1 for the same method and class; a zero denominator is recorded as undefined.

#### Class-Level Visualization

| Figure | File stem |
|---|---|
| Confusion matrices, 10% labels | `01_confusion_matrices_f10` |
| Confusion matrices, 25% labels | `02_confusion_matrices_f25` |
| Confusion matrices, 50% labels | `03_confusion_matrices_f50` |
| Confusion matrices, 100% labels | `04_confusion_matrices_f100` |
| Per-class F1, 10% labels | `05_per_class_f1_f10` |
| Per-class F1, 100% labels | `06_per_class_f1_f100` |
| Per-class precision, 100% labels | `07_per_class_precision_f100` |
| Per-class recall, 100% labels | `08_per_class_recall_f100` |
| Class F1 gain heatmap | `09_class_f1_gain_heatmap` |
| Class-level label efficiency | `10_class_level_label_efficiency` |

All figures were exported in PNG (300 DPI) and PDF formats. The project author inspected the figures and reported no issues. The generated analysis JSON retains its original `manual_visual_inspection: pending` value; the README records the subsequent manual inspection.

Analysis artifacts under `results/metrics/official_test/class_analysis/`:

- `class_metric_gains.csv`
- `class_rankings.csv`
- `top_misclassifications.csv`
- `class_f1_retention.csv`
- `class_analysis_report.json`

Figures: `results/figures/official_test/class_analysis/`.

Reproduction command:

```bash
python -m scripts.analyze_class_performance
```

This is a post-hoc descriptive error analysis of the frozen primary comparison. No test-driven model selection, hyperparameter optimization, or additional primary model training was performed.

### 14.15. Supplementary Linear Probing Results

#### Protocol and technical verification

The frozen-encoder protocol in Sections 4.5 and 6.4 was implemented in `src/models/linear_probe.py`, configured in `configs/linear_probe.yaml`, and executed using separate linear probing runners. The shared supervised epoch functions were reused without changing the primary experiment runner. Encoder state dictionaries, including Batch Normalization buffers, were compared exactly against their initial states after each epoch. Only classifier parameters were passed to the optimizer.

Three five-epoch pilots (100% labels, seed 42) verified the full pipeline. Pilot results are excluded from the main comparison.

| Encoder | Selected epoch | Validation accuracy | Macro F1 | Training time (s) |
|---|---:|---:|---:|---:|
| Random | 5 | 23.00% | 0.1771 | 10.85 |
| ImageNet | 4 | 87.90% | 0.8783 | 10.93 |
| SimCLR | 5 | 68.20% | 0.6850 | 10.95 |

| Verification item | Result |
|---|---:|
| Linear probing unit tests | 18/18 |
| Latest full regression suite | 62/62 |
| MPS smoke tests | 3/3 |
| Pilot runs | 3/3 |
| Main linear probing runs | 36/36 |
| Global matrix preflight | 36 completed, 0 pending, 0 blocked |
| Main encoder integrity checks | 1,210/1,210 |
| Main best-checkpoint metric checks | 216/216 |
| Shared SimCLR source checkpoint SHA-256 | Passed |
| Full-training records used for comparison | 36/36 |
| Aggregated probe configurations | 12 |
| Paired encoder / full-training comparisons | 12 / 12 |
| Reduced-label comparisons | 9 |
| Aggregation output files | 8/8 non-empty |

Each main probe restored its selected checkpoint in a reconstructed model and reproduced six validation metrics (loss tolerance 1e-4; classification metric tolerance 1e-6). The subsequent aggregation validated the recorded reports and checked the current SimCLR source file hash against all 12 SimCLR probe records; it did not reload checkpoints or reevaluate models.

#### Multi-seed validation results

All values are mean ± sample SD (n = 3, ddof = 1). Accuracy is in percent, with SD in percentage points. Macro F1 is on a 0–1 scale.

| Encoder | Labels | Accuracy (%) | Macro F1 | Training time (s) |
|---|---:|---:|---:|---:|
| Random | 10% | 23.67 ± 1.27 | 0.1994 ± 0.0056 | 21.82 ± 2.63 |
| Random | 25% | 27.83 ± 3.93 | 0.2436 ± 0.0575 | 31.12 ± 11.05 |
| Random | 50% | 31.93 ± 1.63 | 0.3017 ± 0.0101 | 59.67 ± 5.09 |
| Random | 100% | 33.07 ± 2.35 | 0.3061 ± 0.0271 | 63.51 ± 10.69 |
| ImageNet | 10% | 83.50 ± 0.44 | 0.8341 ± 0.0042 | 23.34 ± 2.59 |
| ImageNet | 25% | 87.07 ± 0.59 | 0.8706 ± 0.0061 | 27.89 ± 4.86 |
| ImageNet | 50% | 88.17 ± 0.51 | 0.8816 ± 0.0056 | 45.18 ± 12.88 |
| ImageNet | 100% | 89.23 ± 0.32 | 0.8926 ± 0.0035 | 39.66 ± 3.03 |
| SimCLR | 10% | 64.27 ± 0.32 | 0.6427 ± 0.0026 | 17.01 ± 3.18 |
| SimCLR | 25% | 66.87 ± 0.67 | 0.6696 ± 0.0051 | 31.10 ± 8.80 |
| SimCLR | 50% | 69.87 ± 0.15 | 0.6988 ± 0.0010 | 55.94 ± 10.64 |
| SimCLR | 100% | 71.07 ± 0.45 | 0.7114 ± 0.0031 | 60.27 ± 24.28 |

#### Paired encoder comparisons

Accuracy gains (pp), paired by seed and label budget:

| Comparison | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| ImageNet minus Random | 59.83 ± 0.84 | 59.23 ± 3.35 | 56.23 ± 1.96 | 56.17 ± 2.64 |
| SimCLR minus Random | 40.60 ± 1.44 | 39.03 ± 4.24 | 37.93 ± 1.72 | 38.00 ± 2.05 |
| ImageNet minus SimCLR | 19.23 ± 0.65 | 20.20 ± 1.11 | 18.30 ± 0.36 | 18.17 ± 0.76 |

Paired mean Macro F1 gains:

| Comparison | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| ImageNet minus Random | 0.634622 | 0.626959 | 0.579840 | 0.586440 |
| SimCLR minus Random | 0.443286 | 0.425948 | 0.397100 | 0.405275 |
| ImageNet minus SimCLR | 0.191336 | 0.201011 | 0.182739 | 0.181165 |

All three comparison pairs yielded positive accuracy differences in all 12 matched runs per pair. SimCLR's advantage over the frozen random control supports the usefulness of locally learned self-supervised representations without adapting encoder weights. ImageNet produced the strongest linear probe results at every budget, but differences in pretraining data and objectives preclude an isolated causal comparison.

#### Linear probing versus full model training

The following comparisons use the same validation partition, label budgets and matching downstream seeds, not official test metrics. Full training for the Random initialization denotes supervised training from scratch. Positive differences favor full training; negative differences favor probing.

| Initialization | Labels | Probe accuracy (%) | Full accuracy (%) | Full minus probe (pp) | Mean paired full/probe time ratio |
|---|---:|---:|---:|---:|---:|
| Random | 10% | 23.67 | 46.43 | +22.77 | 2.26x |
| Random | 25% | 27.83 | 53.07 | +25.23 | 2.32x |
| Random | 50% | 31.93 | 61.73 | +29.80 | 1.68x |
| Random | 100% | 33.07 | 70.53 | +37.47 | 3.06x |
| ImageNet | 10% | 83.50 | 79.73 | -3.77 | 1.64x |
| ImageNet | 25% | 87.07 | 86.30 | -0.77 | 1.27x |
| ImageNet | 50% | 88.17 | 88.57 | +0.40 | 1.97x |
| ImageNet | 100% | 89.23 | 90.70 | +1.47 | 2.54x |
| SimCLR | 10% | 64.27 | 65.97 | +1.70 | 2.44x |
| SimCLR | 25% | 66.87 | 69.60 | +2.73 | 1.44x |
| SimCLR | 50% | 69.87 | 75.20 | +5.33 | 1.89x |
| SimCLR | 100% | 71.07 | 78.07 | +7.00 | 3.40x |

Differences are computed before rounding. ImageNet probing exceeded full fine-tuning in mean validation accuracy at 10% and 25% labels, while full fine-tuning performed better at 50% and 100%. Regularization through freezing and reduced overfitting are possible explanations, not established mechanisms. SimCLR benefited from full fine-tuning at every budget, with the mean gain increasing as labeled data availability increased. The comparison does not isolate freezing: pretrained full fine-tuning uses learning rate 0.0001, whereas probing uses 0.001, and head initialization procedures and optimization scopes differ.

#### Label efficiency and performance retention

Retention is the mean of seed-matched ratios of reduced-budget accuracy to the same encoder's full-budget accuracy, multiplied by 100. Drops are paired differences in percentage points.

| Encoder | Labels | Saved labels | Accuracy drop (pp) | Retention (%) |
|---|---:|---:|---:|---:|
| Random | 10% | 3,600 | 9.40 | 71.95 |
| Random | 25% | 3,000 | 5.23 | 83.91 |
| Random | 50% | 2,000 | 1.13 | 96.67 |
| ImageNet | 10% | 3,600 | 5.73 | 93.58 |
| ImageNet | 25% | 3,000 | 2.17 | 97.57 |
| ImageNet | 50% | 2,000 | 1.07 | 98.80 |
| SimCLR | 10% | 3,600 | 6.80 | 90.44 |
| SimCLR | 25% | 3,000 | 4.20 | 94.10 |
| SimCLR | 50% | 2,000 | 1.20 | 98.31 |

With 90% fewer labels, both pretrained encoders retained more than 90% of their respective full-label probe accuracy. Retention is relative to each method's own reference and does not imply equal absolute performance or total data efficiency.

#### Computational observations

| Item | Value |
|---|---:|
| Total model parameters | 11,181,642 |
| Trainable probe parameters | 5,130 |
| Trainable parameter reduction | 99.9541% |
| Total completed probe epochs | 1,210 |
| Recorded probe training time (36 runs) | 1,429.50 s |
| Separate probe checkpoint verification time | 19.33 s |
| Sum of three matrix runner durations | 1,827.74 s |
| Main local training including SSL, full training and probes | 24,497.56 s (approximately 6.80 h) |

The last total combines 19,978.10 s of SSL pretraining, 3,089.96 s of primary downstream training and 1,429.50 s of probe training. Pilot runs and separate verification/evaluation durations are excluded. Mean paired full/probe downstream time ratios range from 1.27x to 3.40x. Training timings contain protocol-specific overhead and exclude pretraining; the reduction in trainable parameters does not reduce total model parameter count or establish an inference speedup.

#### Artifacts and visualization

Aggregation artifacts under `results/metrics/linear_probe/aggregated/`:

- `all_linear_probe_runs.csv`, `all_linear_probe_runs.json`
- `aggregated_linear_probe_results.csv`, `aggregated_linear_probe_results.json`
- `encoder_comparison.csv`
- `linear_probe_vs_finetuning.csv`
- `label_efficiency_comparison.csv`
- `aggregation_report.json`

Ten comparative figures were generated under `results/figures/linear_probe/aggregated/`:

| Figure | File stem |
|---|---|
| Accuracy curve | `01_linear_probe_accuracy` |
| Macro F1 curve | `02_linear_probe_macro_f1` |
| Paired accuracy gain over Random | `03_accuracy_gain_over_random` |
| Accuracy retention | `04_accuracy_retention` |
| Seed variability | `05_seed_variability` |
| Probe versus full training | `06_linear_probe_vs_full_training` |
| Full-training performance difference | `07_full_training_performance_gain` |
| Downstream training time | `08_downstream_training_time` |
| Accuracy heatmap | `09_accuracy_heatmap` |
| Accuracy versus training cost | `10_accuracy_vs_training_cost` |

All six source consistency checks passed. The script verified 20/20 PNG/PDF files (PNG at 300 DPI) and generated `linear_probe_visualization_report.json`. Error bars represent sample SD, not confidence intervals; the Macro F1 curve is displayed on a percentage scale. Matplotlib reported a non-fatal font-weight fallback from semibold to bold. The project author inspected the graphs and reported no issues. The generated JSON retains its original `manual_visual_inspection: pending` value; the README records the subsequent manual review.

The supplementary analysis is validation-only and was completed after the primary official-test evaluation. It is exploratory; no official-test results are reported for probes, and no primary checkpoints were retrained or selected using these results. Only one SimCLR pretraining seed is represented. No statistical significance or equivalence is claimed.

---

## 15. Project Structure

    cmp722-computer-vision/
    |
    |-- configs/
    |   |-- baseline.yaml
    |   |-- transfer.yaml
    |   |-- simclr.yaml
    |   |-- simclr_finetune.yaml
    |   |-- linear_probe.yaml
    |
    |-- data/
    |   |-- raw/
    |   |-- splits/
    |
    |-- notebooks/
    |
    |-- src/
    |   |-- data/
    |   |-- models/
    |   |   |-- linear_probe.py
    |   |-- losses/
    |   |-- training/
    |   |-- evaluation/
    |   |-- utils/
    |
    |-- experiments/
    |   |-- run_baseline.py
    |   |-- run_transfer.py
    |   |-- run_supervised.py
    |   |-- run_simclr.py
    |   |-- run_simclr_finetune.py
    |   |-- run_label_efficiency.py
    |   |-- run_linear_probe.py
    |   |-- run_linear_probe_matrix.py
    |
    |-- scripts/
    |   |-- aggregate_results.py
    |   |-- verify_all_checkpoints.py
    |   |-- plot_label_efficiency.py
    |   |-- evaluate_test.py
    |   |-- aggregate_test_results.py
    |   |-- plot_test_results.py
    |   |-- analyze_class_performance.py
    |   |-- test_linear_probe.py
    |   |-- aggregate_linear_probe_results.py
    |   |-- plot_linear_probe_results.py
    |-- tests/
    |   |-- test_linear_probe.py
    |
    |-- checkpoints/
    |   |-- linear_probe/
    |
    |-- results/
    |   |-- metrics/
    |   |   |-- label_efficiency/
    |   |   |-- official_test/
    |   |   |   |-- aggregated/
    |   |   |   |-- class_analysis/
    |   |   |-- linear_probe/
    |   |       |-- aggregated/
    |   |-- figures/
    |   |   |-- label_efficiency/
    |   |   |-- official_test/
    |   |   |   |-- class_analysis/
    |   |   |-- linear_probe/
    |   |       |-- aggregated/
    |   |-- logs/
    |       |-- linear_probe/
    |
    |-- reports/
    |
    |-- README.md

---

## 16. Running the Experiments

All commands should be executed from the project root
with the Python virtual environment activated.

### 16.1. Activate the Environment

    source .venv/bin/activate

### 16.2. Run Automated Tests

    python -m pytest tests/ -v

### 16.3. Supervised Baseline

    python -m experiments.run_baseline \
        --epochs 50 \
        --label-fraction 100 \
        --seed 42

### 16.4. ImageNet Fine-Tuning

    python -m experiments.run_transfer \
        --epochs 50 \
        --label-fraction 100 \
        --seed 42

### 16.5. SimCLR Smoke Test

    python -m scripts.test_simclr

### 16.6. SimCLR Benchmark

    python -m scripts.benchmark_simclr \
        --batch-sizes 64 128 256 \
        --warmup-steps 5 \
        --steps 50

### 16.7. Full SimCLR Pretraining

    caffeinate -i python -m experiments.run_simclr \
        --epochs 50 \
        --batch-size 256 \
        --seed 42

The caffeinate command is specific to macOS and prevents
idle system sleep during training.

On other operating systems, the Python command can be
executed without caffeinate.

### 16.8. Resume Interrupted SSL Pretraining

    caffeinate -i python -m experiments.run_simclr \
        --epochs 50 \
        --batch-size 256 \
        --seed 42 \
        --resume

Resume requires an existing checkpoint and an identical
experiment configuration.

### 16.9. Supervised Checkpoint Verification

    python -m scripts.verify_baseline_checkpoint

    python -m scripts.verify_transfer_checkpoint

Existing experiment outputs are protected against
accidental overwriting.

Previously completed experiments do not need to be
retrained to reproduce checkpoint verification results.

### 16.10. SimCLR Downstream Fine-Tuning

```bash
python -m scripts.verify_simclr_checkpoint
python -m scripts.test_simclr_finetune
python -m experiments.run_simclr_finetune --epochs 50 --label-fraction 100 --seed 42
python -m scripts.verify_simclr_finetune_checkpoint
```

### 16.11. Complete Label-Efficiency Matrix

```bash
python -m experiments.run_label_efficiency --seeds 42 123 3407 --dry-run
python -m experiments.run_label_efficiency --seeds 42 123 3407
```

Completed runs are skipped; conflicting or incomplete outputs are blocked. Existing completed experiments do not need retraining.

### 16.12. Validation Aggregation, Verification and Figures

```bash
python -m scripts.aggregate_results
python -m scripts.verify_all_checkpoints
python -m scripts.plot_label_efficiency
```

### 16.13. Official Test Evaluation and Aggregation

```bash
python -m scripts.evaluate_test
python -m scripts.aggregate_test_results
```

The evaluation requires completed aggregation and checkpoint verification and refuses to overwrite an existing official test output directory. For the completed study, use the saved test records; aggregation can be repeated without model evaluation. Interrupted test evaluation has no automatic resume support.

### 16.14. Official Test Visualization

```bash
python -m scripts.plot_test_results
```

### 16.15. Class-Level Performance Analysis

```bash
python -m scripts.analyze_class_performance
```

Both commands use previously verified results and require no model retraining or additional inference. They regenerate their derived output files without changing the original test predictions or checkpoints.

### 16.16. Supplementary Linear Probing

```bash
python -m scripts.test_linear_probe
python -m experiments.run_linear_probe_matrix --dry-run
```

Example pilot (excluded from the main matrix):

```bash
python -m experiments.run_linear_probe --initialization simclr --label-fraction 100 --seed 42 --epochs 5 --pilot
```

To reproduce the main matrix when outputs are absent, execute sequentially:

```bash
caffeinate -i python -m experiments.run_linear_probe_matrix --seeds 42
caffeinate -i python -m experiments.run_linear_probe_matrix --seeds 123
caffeinate -i python -m experiments.run_linear_probe_matrix --seeds 3407
```

The matrix runner skips verified completed runs and blocks incomplete or conflicting outputs. Existing pilot outputs are protected. The SimCLR probe requires the verified epoch-50 encoder checkpoint; ImageNet probing requires the designated pretrained weights. For the completed study, the dry-run and derived analyses below do not retrain models.

### 16.17. Linear Probing Aggregation and Visualization

```bash
python -m scripts.aggregate_linear_probe_results
python -m scripts.plot_linear_probe_results
```

Aggregation requires the 36 completed probes, the existing primary validation `all_runs.json`, and the original SimCLR encoder for hash verification. The scripts regenerate derived artifacts without modifying primary results or model checkpoints.

---

## 17. Experiment Tracking and Reproducibility

The project includes:

- YAML-based experiment configurations
- Reproducible dataset split manifests
- Controlled random seeds
- CSV and JSON metric logging
- TensorBoard training logs
- Training curve visualization
- Checkpoint-based model selection
- Atomic checkpoint replacement
- SSL resume support
- Independent checkpoint verification

Large datasets, model checkpoints, and generated
training logs are intended to remain outside Git
version control.

Experiment configurations, source code, tests, and
selected result summaries should be version controlled.

---

## 18. Testing and Verification

The latest confirmed automated regression suite passed all 62 tests in 10.08 seconds during linear probing development. The earlier pre-test suite passed 44 tests in 8.53 seconds.

| Test category | Verified tests |
|---|---:|
| Data pipeline | 8/8 |
| Evaluation metrics | 4/4 |
| ResNet models | 3/3 |
| NT-Xent contrastive loss | 11/11 |
| SimCLR model | 5/5 |
| SSL checkpoint management | 4/4 |
| SSL encoder weight transfer | 9/9 |
| Frozen-encoder linear probing | 18/18 |
| Total | 62/62 |

SSL checkpoint tests cover save-load consistency, resume consistency on a small CPU model, configuration mismatch rejection and atomic checkpoint writing. Operational resume and encoder export were verified on MPS.

| Additional verification | Result |
|---|---:|
| SimCLR pretraining checkpoint checks | 10/10 |
| Downstream checkpoint restoration | 36/36 |
| Validation metric comparisons | 216/216 |
| Test prediction metric checks | 180/180 |
| Test confusion matrix checks | 36/36 |
| Test per-class metric checks | 1,440/1,440 |
| Test aggregation files | 9/9 non-empty |
| Official test visualization consistency checks | 5/5 |
| Official test visualization artifacts | 21/21 non-empty |
| Class analysis consistency checks | 7/7 |
| Verified class analysis records | 120/120 |
| Verified aggregated confusion matrices | 12/12 |
| Class analysis matrix accuracy checks | 12/12 |
| Class recall consistency checks | 120/120 |
| Macro metric consistency checks | 36/36 |
| Class analysis output artifacts | 25/25 non-empty |
| Linear probing MPS smoke tests | 3/3 |
| Linear probing pilots | 3/3 |
| Main probe runs / global preflight | 36/36 |
| Main probe checkpoint metric checks | 216/216 |
| Main probe encoder integrity checks | 1,210/1,210 |
| SimCLR source hash consistency | Passed |
| Probe aggregation artifacts | 8/8 non-empty |
| Probe visualization source checks | 6/6 |
| Probe visualization image files | 20/20 |

The 62 unit/regression tests are distinct from experiment verification checks. The latest regression run was performed after the linear probe model tests were added and before the probe smoke test and experiment runners were completed. Subsequent runner, aggregation and visualization executions are documented separately; no later full regression run is claimed.

---

## 19. Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Scikit-learn
- Matplotlib
- PyYAML
- TensorBoard
- Pytest
- Apple Metal Performance Shaders (MPS)

---

## 20. Experimental Limitations

The current study has several methodological limitations.

### Different Pretraining Data Sources

ImageNet transfer learning and SimCLR use different
pretraining datasets and learning objectives.

Therefore, observed performance differences cannot
be attributed exclusively to the learning objective.

### External Pretraining Cost

The computational cost of the original ImageNet
pretraining process is not available within the
local experimental pipeline.

Only local downstream fine-tuning cost is measured
for the ImageNet-based method.

### Potential Dataset Overlap

Exact-image duplication is addressed within the
available STL-10 partitions.

Near-duplicate images and potential overlap with
external ImageNet pretraining data are not ruled out.

### Computational Budget

The SimCLR pretraining configuration is adapted
to the available computational resources.

The selected batch size and 50-epoch pretraining
budget are not claimed to be globally optimal.

### Pretraining Seed Variability

A single locally pretrained SimCLR encoder is used
for all SimCLR downstream experiments.

The study does not currently estimate variability
across independent SSL pretraining runs.

### Hyperparameter Differences

The scratch and pretrained models use different
learning rates.

Consequently, the comparison evaluates complete
training strategies rather than isolating the
effect of weight initialization alone.

### Generalization Gap Measurement

Training accuracy is calculated during optimization
using augmented training inputs.

The observed train-validation accuracy difference
is therefore treated as an indicative measure,
rather than an exact matched generalization gap.

### Limited Seed and Dataset Coverage

The study uses three downstream seeds, fixed nested training subsets, a fixed validation split and one SSL encoder. The sample SD is descriptive; statistical significance, equivalence and variability across independently pretrained SSL encoders are not established. The custom STL-10 split differs from the standard predefined training folds.

### Test Evaluation and Representation Analysis

Official test evaluation is complete and was not used for model selection. Exact test-image overlap was screened before SSL training, but near-duplicates and external ImageNet overlap remain unverified. The same test images are reused across seeds; pooled predictions are not independent observations. Supplementary linear probing is complete on the validation partition only; t-SNE representation visualization and pure inference benchmarking remain pending. Additional exploratory analyses must be distinguished from the frozen primary comparison. The completed class-level analysis is descriptive: positive differences in seed means do not imply positive differences in every seed, and error patterns do not establish causal explanations.

### Supplementary Linear Probing Limitations

Probing was conducted after primary test evaluation and is an exploratory, validation-only analysis. Validation was used for checkpoint selection, so these scores are not independent test estimates. The random frozen control varies with downstream seed, whereas ImageNet and SimCLR encoders remain fixed. Full training and probing differ in optimization scope, classifier initialization procedure and (for pretrained models) learning rate. The observed differences do not establish a causal effect of freezing, overfitting or representation degradation. Timing includes differing logging and integrity-check overhead, and trainable parameter reduction does not imply reduced inference cost. Only three downstream seeds and one SSL pretraining seed were evaluated.

---

## 21. Project Status

### Phase 1: Project Setup

- [x] Project directory structure
- [x] Python virtual environment
- [x] Dependency setup
- [x] Apple MPS verification

### Phase 2: Dataset Preparation

- [x] STL-10 dataset acquisition
- [x] Exploratory data analysis
- [x] Class distribution analysis
- [x] Image statistics
- [x] Exact duplicate detection
- [x] Data leakage audit
- [x] Clean unlabeled dataset generation
- [x] Reproducible stratified dataset splits
- [x] Nested labeled data subsets
- [x] Independent split verification

### Phase 3: Supervised Baseline

- [x] Common ResNet-18 architecture
- [x] Supervised training pipeline
- [x] Evaluation metrics
- [x] Experiment logging
- [x] Baseline pilot experiment
- [x] Full baseline training (100%, seed 42)
- [x] Baseline checkpoint verification

### Phase 4: ImageNet Transfer Learning

- [x] Shared supervised experiment runner
- [x] ImageNet pretrained weight initialization
- [x] Full fine-tuning smoke test
- [x] Regression tests
- [x] ImageNet pilot experiment
- [x] Full ImageNet fine-tuning (100%, seed 42)
- [x] ImageNet checkpoint verification

### Phase 5: SimCLR Implementation

- [x] Two-view augmentation pipeline
- [x] SimCLR encoder architecture
- [x] Nonlinear projection head
- [x] NT-Xent contrastive loss
- [x] Contrastive loss unit tests
- [x] SimCLR model unit tests
- [x] Apple MPS smoke test
- [x] Batch size benchmark
- [x] SSL training configuration

### Phase 6: Self-Supervised Pretraining

- [x] SSL training loop
- [x] SSL experiment runner
- [x] Checkpoint management
- [x] Resume mechanism
- [x] Controlled pause verification
- [x] Pilot resume verification
- [x] Pilot encoder export
- [x] Full 50-epoch SimCLR pretraining
- [x] Final encoder export
- [x] Expanded automated test result documentation
- [x] Full SimCLR checkpoint verification

### Phase 7: Downstream Fine-Tuning

- [x] SimCLR encoder weight-loading integration
- [x] Downstream classification head
- [x] Encoder transfer verification
- [x] SSL weight transfer unit tests (9/9 passed)
- [x] SimCLR fine-tuning smoke test
- [x] Shared supervised runner integration
- [x] SimCLR fine-tuning entry point
- [x] CLI verification
- [x] Regression tests (44/44 passed)
- [x] SimCLR fine-tuning pilot (5/5 epochs)
- [x] Full SimCLR fine-tuning (100%, seed 42)
- [x] Downstream checkpoint verification


### Phase 8: Label Efficiency Experiments

- [x] Automated experiment runner and legacy metadata compatibility
- [x] Seed 42 experiments (12/12)
- [x] Seed 123 experiments (12/12)
- [x] Seed 3407 experiments (12/12)
- [x] Complete downstream matrix (36/36)
- [x] Result aggregation and protocol consistency checks
- [x] Multi-seed mean and sample standard deviation
- [x] Paired validation performance comparisons
- [x] Independent checkpoint verification (36/36)
- [x] Validation metric reproduction (216/216)
- [x] Validation figure generation (10 figures, 20 files)
- [x] Visualization output file verification
- [ ] Manual figure quality inspection

**Status:** Core experimental tasks completed.

### Phase 9: Comparative and Representation Analysis

- [x] Pre-test regression verification (44/44)
- [x] Test dataset, loader, class ordering and transform verification
- [x] Official test evaluation (36/36)
- [x] Saved prediction metric verification (180/180)
- [x] Confusion matrix verification (36/36)
- [x] Per-class metric verification (1,440/1,440)
- [x] Official test result aggregation (36/36)
- [x] Multi-seed test accuracy and Macro F1 analysis
- [x] Paired test performance and reduced-label comparisons
- [x] Validation-test comparison
- [x] Test aggregation artifact verification (9/9)
- [x] Official test figure generation (10 figures, 20 figure files)
- [x] Official test visualization artifact verification (21/21)
- [x] Manual test figure inspection (project author)
- [x] Confusion matrix visualization and interpretation
- [x] Per-class precision, recall and F1 analysis
- [x] Class-level performance gains and rankings
- [x] Misclassification and class-level label-efficiency analysis
- [x] Class-level metric consistency verification
- [x] Class analysis figure generation (10 figures, 20 figure files)
- [x] Class analysis artifact verification (25/25)
- [x] Manual class analysis figure inspection (project author)
- [x] Frozen-encoder linear probing implementation and unit tests (18/18)
- [x] Expanded regression suite (62/62)
- [x] MPS smoke tests and pilots (3/3 each)
- [x] Main linear probing matrix (36/36) and global verification
- [x] Probe checkpoint metric reproduction (216/216) and encoder integrity (1,210 checks)
- [x] Shared SimCLR source checkpoint hash verification
- [x] Linear probing aggregation and paired validation comparisons
- [x] Linear probing visualization (10 figures, 20 files)
- [x] Manual linear probing figure inspection (project author)
- [x] Phase 9E documentation update
- [ ] t-SNE representation visualization (supplementary)
- [ ] Inference latency and throughput benchmark
- [ ] Final computational cost analysis
- [ ] Final research findings and limitations synthesis

**Status:** In progress.

### Phase 10: Final Deliverables

- [ ] Academic report
- [ ] Final experimental tables
- [ ] Final figures
- [ ] Research limitations and future work
- [ ] Repository documentation review
- [ ] Source code submission

---


## 22. Current Development Status

The three primary learning strategies have been implemented and evaluated. SimCLR completed 50 epochs of self-supervised pretraining on 87,447 cleaned unlabeled images. All 36 primary downstream runs were completed, aggregated, independently verified on validation data and evaluated on the official test partition. An additional 36 frozen-encoder linear probes were completed and verified on validation data only (72 downstream runs in total, excluding pilots).


**Current Phase:** Phase 9F - t-SNE Representation Visualization (next planned activity)

**Completed Major Phases:** 8/10 (core tasks)

**Total Comparative Analysis Figures:** 40 (80 PNG/PDF figure files)

### Principal Research Findings

- ImageNet achieved the highest mean test accuracy and Macro F1 across all label budgets (89.41% accuracy at full labels).
- SimCLR exceeded Scratch in all 12 matched test comparisons, with mean gains increasing from 8.35 pp at full labels to 21.87 pp at 10% labels.
- SimCLR with 1,000 labeled images achieved 69.43% mean test accuracy versus 69.72% for Scratch with 4,000 labels (paired difference -0.28 pp).
- SimCLR with 2,000 labels exceeded full-data Scratch in all three seeds (mean paired gain +4.53 pp).
- Both SimCLR and ImageNet improved mean F1 over Scratch in all 40 class-budget comparisons per method. At 10% labels, SimCLR class-level gains ranged from 14.53 to 26.87 pp.
- Dog had the lowest mean class F1 for all methods at 10% labels.
- The validation performance trends were preserved on the official test set. These findings are descriptive, not claims of statistical significance or equivalence.
- Supplementary validation probes showed SimCLR accuracy gains over the frozen random control of 37.93–40.60 pp across label budgets, positive in all 12 matched runs.
- ImageNet probing achieved 83.50% validation accuracy with 400 labels, exceeding its full fine-tuning mean of 79.73% under the evaluated protocols.
- SimCLR probing retained 90.44% of its full-label accuracy with 400 labels; full fine-tuning improved its mean accuracy by 1.70–7.00 pp across budgets.
- Probing optimized only 5,130 parameters (99.9541% fewer trainable parameters), without changing total model size.

### Current Development Phase

Phases 9A–9E are complete. Phase 9F (supplementary t-SNE representation visualization) is next. The primary 36-run comparison remains frozen; no additional primary model training or test-driven tuning is planned.

### Remaining Research Activities

- Complete the outstanding manual inspection of validation figures.
- Conduct supplementary t-SNE representation visualization.
- Benchmark inference latency and throughput separately from test evaluation time.
- Finalize computational cost comparisons, research findings and limitations.
- Prepare the final academic report and source code repository.

| Status item | Result |
|---|---|
| Project status | Active development |
| Completed major phases | 8/10 (core tasks) |
| Latest automated regression tests | 62/62 passed (10.08 s) |
| SSL pretraining | 50/50 epochs |
| SSL checkpoint verification | 10/10 passed |
| SSL weight transfer unit tests | 9/9 passed |
| Downstream experiments | 36/36 completed |
| Validation aggregation | 36/36 passed |
| Independent checkpoint verification | 36/36 passed |
| Validation metric reproduction | 216/216 passed |
| Validation figures | 10 generated (20 files) |
| Official test evaluation | 36/36 completed |
| Official test image evaluations | 288,000 |
| Official test evaluation duration | 108.45 s |
| Test aggregation | 36/36 passed |
| Test prediction metric verification | 180/180 passed |
| Confusion matrix verification | 36/36 passed |
| Per-class metric verification | 1,440/1,440 passed |
| Test aggregation artifacts | 9/9 generated |
| Official test visualization | Completed (10 figures, 20 figure files) |
| Official test visualization artifacts | 21/21 non-empty |
| Manual test figure inspection | Passed (project author) |
| Class-level analysis | Completed |
| Verified class records / matrices | 120/120 / 12/12 |
| Class recall / macro metric checks | 120/120 / 36/36 |
| Class gain / ranking / error / retention records | 80 / 120 / 60 / 90 |
| SimCLR positive class-budget mean F1 gains | 40/40 |
| ImageNet positive class-budget mean F1 gains | 40/40 |
| Class analysis figures | 10 generated (20 figure files) |
| Class analysis artifacts | 25/25 non-empty |
| Manual class analysis figure inspection | Passed (project author) |
| Linear probing main runs | 36/36 completed |
| Total primary and supplementary downstream runs | 72/72 completed |
| Probe checkpoint metric reproduction | 216/216 passed |
| Probe encoder integrity checks | 1,210/1,210 |
| Probe aggregation artifacts | 8/8 non-empty |
| Probe visualization | 10 figures, 20 verified files |
| Manual probe figure inspection | Passed (project author) |
| Total comparative figures | 40 (80 figure files) |
| Manual validation figure inspection | Pending |
| t-SNE representation visualization | Pending |
| Inference benchmark | Pending |
| Final computational cost and findings synthesis | Pending |
| Final academic report | Pending |

---

## 23. References

1. Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020).
   A Simple Framework for Contrastive Learning of Visual
   Representations.
   Proceedings of the 37th International Conference on
   Machine Learning (ICML), PMLR 119, 1597-1607.

   https://proceedings.mlr.press/v119/chen20j.html

2. He, K., Zhang, X., Ren, S., and Sun, J. (2016).
   Deep Residual Learning for Image Recognition.
   IEEE Conference on Computer Vision and Pattern Recognition
   (CVPR), 770-778.

   https://arxiv.org/abs/1512.03385

3. Coates, A., Ng, A., and Lee, H. (2011).
   An Analysis of Single-Layer Networks in Unsupervised
   Feature Learning.
   Proceedings of the Fourteenth International Conference
   on Artificial Intelligence and Statistics (AISTATS).

   https://proceedings.mlr.press/v15/coates11a.html

4. STL-10 Dataset.

   https://cs.stanford.edu/~acoates/stl10/

5. PyTorch Documentation.

   https://pytorch.org/docs/stable/

6. Torchvision ResNet-18 Documentation.

   https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
