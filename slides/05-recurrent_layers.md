# Recurrent Layers

---

## Mathematical Foundations

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Calculus & Linear Algebra</div>
        <div class="timeline-text">Basis for optimization algorithms and machine learning model operations</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 1676; --end-year: 1951;" data-timeline-fragments-select="1676:0,1805:0,1809:0,1847:0,1951:0">
        {{TIMELINE:timeline_calculus_linear_algebra}}
    </div>
</div>

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Probability & Statistics</div>
        <div class="timeline-text">Basis for Bayesian methods, statistical inference, and generative models</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 1676; --end-year: 1951;" data-timeline-fragments-select="1815:0">
        {{TIMELINE:timeline_probability_statistics}}
    </div>
</div>

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Information & Computation</div>
        <div class="timeline-text">Foundations of algorithmic thinking and information theory</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 1676; --end-year: 1951;" data-timeline-fragments-select="1843:0,1936:0,1947:0,1948:0">
        {{TIMELINE:timeline_information_computation}}
    </div>
</div>

<div class="fragment" data-fragment-index="1"></div>

---

## Early History of Neural Networks

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Architectures & Layers</div>
        <div class="timeline-text">Evolution of network architectures and layer innovations</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 1943; --end-year: 2012;" data-timeline-fragments-select="1943:0,1957:0,1965:0,1979:0,2012:0,1982:1,1989:1">
        {{TIMELINE:timeline_early_nn_architectures}}
    </div>
</div>

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Training & Optimization</div>
        <div class="timeline-text">Methods for efficient learning and gradient-based optimization</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 1943; --end-year: 2012;" data-timeline-fragments-select="1967:0,1970:0,1986:0,1992:0,2009:0,2010:0,2012:0">
        {{TIMELINE:timeline_early_nn_training}}
    </div>
</div>

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Software & Datasets</div>
        <div class="timeline-text">Tools, platforms, and milestones that enabled practical deep learning</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 1943; --end-year: 2012;" data-timeline-fragments-select="2002:0,2007:0,">
        {{TIMELINE:timeline_early_nn_software}}
    </div>
</div>

<div class="fragment" data-fragment-index="2"></div>

---

## The Deep Learning Era

<!-- Layers & Architectures Timeline -->
<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Deep architectures</div>
        <div class="timeline-text">Deep architectures and generative models transforming AI capabilities</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 2013; --end-year: 2023;" data-timeline-fragments-select="2016:0">
        {{TIMELINE:timeline_deep_architectures}}
    </div>
</div>

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Training & Optimization</div>
        <div class="timeline-text">Advanced learning techniques and representation learning breakthroughs</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 2013; --end-year: 2023;" data-timeline-fragments-select="2015:0,2016:0">
        {{TIMELINE:timeline_deep_training}}
    </div>
</div>

<div class="timeline-container" style="flex-direction: row;">
    <div style="width: 20%;">
        <div class="timeline-title">Software & Applications</div>
        <div class="timeline-text">Practical deployment and mainstream adoption of deep learning systems</div>
    </div>
    <div class="timeline" style="width: 80%; --start-year: 2013; --end-year: 2023;" data-timeline-fragments-select="2017:0">
        {{TIMELINE:timeline_deep_software}}
    </div>
</div>

---

## Recap: Linear Layers

<div class="fragment appear-vanish" data-fragment-index="0">

- Linear layers are the building blocks of neural networks, consisting of weights and biases
- A linear layer with one output and a step activation function is named a perceptron
- In order to stack multiple linear layers and learn complex patterns, we need a differentiable non-linear activation function
- Common activation functions include ReLU, sigmoid, and tanh

</div>

<div class="fragment" data-fragment-index="0">

- The forward pass of a multi-layer perceptron (MLP) consists of multiple linear transformations followed by non-linear activations
- In the backward pass, we "go back" through the network to update the weights using gradient descent.

</div>

<div class="fragment" data-fragment-index="1" style="font-size: 0.70em;">

<div style="display: flex; gap: 40px;">

<div style="flex: 1;">

**Forward Pass**:
1. Input: $\mathbf{h}^{(0)} = \mathbf{x}$
2. For $l = 1, \ldots, L$:
   - $\mathbf{z}^{(l)} = \mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$
   - $\mathbf{h}^{(l)} = \sigma(\mathbf{z}^{(l)})$
3. Output: $\hat{\mathbf{y}} = \mathbf{h}^{(L)}$
4. Loss: $\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})$

</div>

<div style="flex: 1;">

**Backward Pass**:

1. Output layer: $\boldsymbol{\delta}^{(L)} = \frac{\partial \mathcal{L}}{\partial \hat{\mathbf{y}}} \odot \sigma'(\mathbf{z}^{(L)})$
2. For $l = L-1, \ldots, 1$:
   - $\boldsymbol{\delta}^{(l)} = [(\mathbf{W}^{(l+1)})^\top \boldsymbol{\delta}^{(l+1)}] \odot \sigma'(\mathbf{z}^{(l)})$
3. Gradients for all layers:
   - $\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\mathbf{h}^{(l-1)})^\top$
   - $\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}$

</div>

</div>

</div>

<div class="image-overlay fragment highlight" style="width: 78%;">

Linear layers have limitations in modeling sequential data!

</div>

---

## Recap: Convolutional Layers

<div style="font-size: 0.85em;">

<div class="fragment" data-fragment-index="0">

- Convolutional layers apply learnable FIR filters, enabling translation invariance and local pattern recognition

</div>


<div class="fragment appear-vanish" data-fragment-index="0">

- They handle variable-length inputs with fewer parameters than fully connected layers
- Multi-channel convolutions learn diverse features through parallel kernels applied across all input channels
- Options include padding, stride, and dilation to control receptive field and output dimensions
- Pooling layers (max/average) reduce spatial dimensions, helping decrease computational load

</div>

<div class="fragment" data-fragment-index="0">

- Transposed convolutions upsample feature maps for generative models and segmentation tasks
- In backpropagation, weight gradients are computed via convolution, and error propagation uses full convolution with flipped kernels

</div>

</div>

<div class="fragment" data-fragment-index="1" style="font-size: 0.70em; display: flex; gap: 40px;">

<div style="flex: 1;">

**Forward Pass**:
1. Input: $\mathbf{h}^{(0)} = \mathbf{x}$
2. For $l = 1, \ldots, L$:
   - $z^{(l)}[n] = \sum_{k=0}^{M-1} w^{(l)}[k] h^{(l-1)}[n-k] + b^{(l)}$
   - $h^{(l)}[n] = \sigma(z^{(l)}[n])$
3. Output: $\hat{\mathbf{y}} = \mathbf{h}^{(L)}$
4. Loss: $\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})$

</div>

<div style="flex: 1;">

**Backward Pass**:

1. Output layer: $\delta^{(L)}[n] = \frac{\partial \mathcal{L}}{\partial \hat{y}[n]} \cdot \sigma'(z^{(L)}[n])$
2. For $l = L-1, \ldots, 1$:
   - $\delta^{(l)}[n] = \left[\sum_{k=0}^{M-1} \delta^{(l+1)}[n+k] w^{(l+1)}[k]\right] \sigma'(z^{(l)}[n])$
3. Gradients for all layers:
   - $\frac{\partial \mathcal{L}}{\partial w^{(l)}[k]} = \sum_{n} \delta^{(l)}[n] h^{(l-1)}[n-k]$
   - $\frac{\partial \mathcal{L}}{\partial b^{(l)}} = \sum_{n} \delta^{(l)}[n]$

</div>

</div>

<div class="image-overlay fragment highlight" style="width: 78%; text-align: left;">

Can convolutional layers capture long-range temporal dependencies?

- Limited: Standard convolutions have fixed, small receptive fields (kernel size $M$)
- Stacking layers increases receptive field, but grows linearly with depth
- Dilated convolutions expand receptive field exponentially, but still bound to fixed context windows

</div>

---

## WaveNet: Dilated Causal Convolutions

<div style="text-align: center; margin-top: 120px;">
    <img width="60%" src="assets/images/05-recurrent_layers/wavenet.gif">
    <div class="reference" style="margin-top: 10px; text-align: center;">
        Oord, A. van den, Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., & Kavukcuoglu, K. (2016). WaveNet: A Generative Model for Raw Audio (No. arXiv:1609.03499). https://doi.org/10.48550/arXiv.1609.03499
    </div>
</div>

---

## Vanilla Recurrent Layers

- Recurrent layers are designed to handle sequential data by maintaining a hidden state that captures information from previous time steps
- They process input sequences one element at a time, updating the hidden state at each step
- The hidden state allows the network to retain memory of past inputs, enabling it to learn temporal dependencies

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/vanilla_rnn.png" alt="Different Space Regions" style="width: 70%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

---

## Vanilla Recurrent Layers

- Recurrent layers are designed to handle sequential data by maintaining a hidden state that captures information from previous time steps
- They process input sequences one element at a time, updating the hidden state at each step
- The hidden state allows the network to retain memory of past inputs, enabling it to learn temporal dependencies

<div class="formula fragment appear-vanish" data-fragment-index="0">
$$
\begin{aligned}
\mathbf{h}_t &= f_{\boldsymbol{\theta}}(\mathbf{x}_t, \mathbf{h}_{t-1}) \\
\mathbf{h}_t &= \sigma(\mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b}_{x} + \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{b}_h)
\end{aligned}
$$
</div>

<div class="formula fragment appear-vanish" data-fragment-index="1">
$$
\begin{aligned}
\mathbf{h}_t &= f_{\boldsymbol{\theta}}(\mathbf{x}_t, \mathbf{h}_{t-1}) \\
\mathbf{h}_t &= \sigma(\mathbf{W}_{xh} \mathbf{x}_t + \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{b})
\end{aligned}
$$
</div>

<div class="fragment" data-fragment-index="2" style="font-size: 0.85em; margin-top: 40px;">

**Alternative formulation**: The computation can be expressed as concatenation followed by a single linear transformation:

<div class="formula" style="margin-top: 20px;">
$$
\mathbf{h}_t = \sigma(\mathbf{W} [\mathbf{x}_t; \mathbf{h}_{t-1}] + \mathbf{b})
$$
</div>
<div>
where $[\mathbf{x}_t; \mathbf{h}_{t-1}]$ denotes concatenation and $\mathbf{W} = [\mathbf{W}_{xh} \mid \mathbf{W}_{hh}]$. This is mathematically equivalent but often more efficient to implement.
</div>
</div>

---

## Vanilla Recurrent Layer - Forward Propagation

<div style="font-size: 0.90em;">

**Forward Pass** (compute hidden states for $t = 1, \ldots, T$):

<div class="fragment" data-fragment-index="1">

<div class="formula" style="margin-top: 20px;">
$$
\begin{aligned}
\mathbf{z}_t &= \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{b} \\
\mathbf{h}_t &= \sigma(\mathbf{z}_t)
\end{aligned}
$$
</div>

where:
- $\mathbf{W}_{xh} \in \mathbb{R}^{M \times N}$ maps input to hidden state
- $\mathbf{W}_{hh} \in \mathbb{R}^{M \times M}$ maps previous hidden to current hidden
- $\mathbf{b} \in \mathbb{R}^{M}$ is the bias vector
- $\sigma(\cdot)$ is the activation function (e.g., tanh, sigmoid)
- $\mathbf{h}_0$ is initialized (often to zeros)

</div>

</div>

---

## Backpropagation Through Time (BPTT)

<div class="highlight" style="margin-top: 80px; text-align: center;">
How do we train a recurrent neural network across multiple time steps?
</div>

<div class="fragment" data-fragment-index="1">
Unrolled through time, a recurrent network is a <strong>deep network with one layer per time step</strong>, and all these layers <strong>share the same weights</strong> $\mathbf{W}_{xh}$, $\mathbf{W}_{hh}$ and $\mathbf{b}$:

<div class="formula" style="margin-top: 40px;">
$$
\mathbf{h}_0 \xrightarrow{\;\mathbf{W}_{hh}\;} \mathbf{h}_1 \xrightarrow{\;\mathbf{W}_{hh}\;} \mathbf{h}_2 \xrightarrow{\;\mathbf{W}_{hh}\;} \cdots \xrightarrow{\;\mathbf{W}_{hh}\;} \mathbf{h}_T \longrightarrow \mathcal{L}_T
$$
</div>

</div>

<div class="fragment" data-fragment-index="2" style="margin-top: 40px;">
→ We can use backpropagation as we know it from the MLP: the layer index $l$ simply becomes the time index $t$.
</div>

---

## BPTT: Following the Error Back in Time

<div style="display: flex; gap: 50px; align-items: flex-start;">

<div style="width: 41%; text-align: center;">
    <img src="assets/images/05-recurrent_layers/bptt_vanilla_rnn.png" alt="Error of one time step flowing back through the unrolled RNN" style="width: 100%; margin: 0;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

<div style="width: 59%; font-size: 0.77em;">

<div>
The output at each time step is the hidden state $\mathbf{h}_t$ (in the figure: $\mathbf{o}_t$), which gives a loss $\mathcal{L}_t$. We follow the error $\boldsymbol{\delta}_t = \frac{\partial \mathcal{L}_3}{\partial \mathbf{z}_t}$ of <strong>one</strong> loss, $\mathcal{L}_3$:
</div>

<div class="fragment" data-fragment-index="1" style="margin-top: 25px;">
<strong style="color: #E66438;">↓ From the loss into time step 3</strong>
<div class="formula" style="margin: 12px 0; padding: 14px 30px; border-left-color: #E66438;">
$$
\boldsymbol{\delta}_3 = \frac{\partial \mathcal{L}_3}{\partial \mathbf{h}_3} \odot \sigma'(\mathbf{z}_3)
$$
</div>
</div>

<div class="fragment" data-fragment-index="2" style="margin-top: 25px;">
<strong style="color: #E69138;">← Back in time, step by step</strong>
<div class="formula" style="margin: 12px 0; padding: 14px 30px; border-left-color: #E69138;">
$$
\begin{aligned}
\boldsymbol{\delta}_2 &= \left[\mathbf{W}_{hh}^\top \boldsymbol{\delta}_3\right] \odot \sigma'(\mathbf{z}_2) \\
\boldsymbol{\delta}_1 &= \left[\mathbf{W}_{hh}^\top \boldsymbol{\delta}_2\right] \odot \sigma'(\mathbf{z}_1)
\end{aligned}
$$
</div>
</div>

<div class="fragment" data-fragment-index="3" style="margin-top: 25px;">
<strong style="color: #C99A10;">↓ Collect the gradient: same weights at every time step, so we add up</strong>
<div class="formula" style="margin: 12px 0; padding: 14px 30px; border-left-color: #F1C232;">
$$
\frac{\partial \mathcal{L}_3}{\partial \mathbf{W}_{xh}} = \boldsymbol{\delta}_3 \mathbf{x}_3^\top + \boldsymbol{\delta}_2 \mathbf{x}_2^\top + \boldsymbol{\delta}_1 \mathbf{x}_1^\top
$$
</div>
</div>

</div>

</div>

---

## BPTT: Same Recipe as for the MLP

<div style="display: flex; gap: 40px; font-size: 0.8em;">

<div style="flex: 1;">
<strong>MLP</strong>: error $\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}$ from layer $l+1$ to layer $l$
<div class="formula" style="padding: 20px 30px;">
$$
\begin{aligned}
\mathbf{z}^{(l)} &= \mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)} \\[0.9em]
\boldsymbol{\delta}^{(l)} &= \left[\textcolor{#E69138}{(\mathbf{W}^{(l+1)})^\top} \boldsymbol{\delta}^{(l+1)}\right] \odot \sigma'(\mathbf{z}^{(l)}) \\[0.9em]
\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} &= \boldsymbol{\delta}^{(l)} (\mathbf{h}^{(l-1)})^\top
\end{aligned}
$$
</div>

</div>

<div style="flex: 1;">
<strong>RNN</strong>: error $\boldsymbol{\delta}_t = \frac{\partial \mathcal{L}_T}{\partial \mathbf{z}_t}$ from time step $t+1$ to time step $t$
<div class="formula" style="padding: 20px 30px;">
$$
\begin{aligned}
\mathbf{z}_t &= \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b} \\[0.9em]
\boldsymbol{\delta}_t &= \left[\textcolor{#E69138}{\mathbf{W}_{hh}^\top} \boldsymbol{\delta}_{t+1}\right] \odot \sigma'(\mathbf{z}_t) \\[0.9em]
\frac{\partial \mathcal{L}_T}{\partial \mathbf{W}_{hh}} &= \sum_{t=1}^{T} \boldsymbol{\delta}_t \mathbf{h}_{t-1}^\top
\end{aligned}
$$
</div>

</div>

</div>

<div class="fragment" data-fragment-index="1" style="font-size: 0.8em; margin-top: 10px;">
The other gradients follow the same pattern: $\frac{\partial \mathcal{L}_T}{\partial \mathbf{W}_{xh}} = \sum_{t=1}^{T} \boldsymbol{\delta}_t \mathbf{x}_t^\top$ and $\frac{\partial \mathcal{L}_T}{\partial \mathbf{b}} = \sum_{t=1}^{T} \boldsymbol{\delta}_t$.<br>
With a loss at every time step, $\mathcal{L} = \sum_{t=1}^{T} \mathcal{L}_t$, we add up the gradients of all $\mathcal{L}_t$.
</div>

<div class="fragment highlight" data-fragment-index="2" style="font-size: 0.9em; margin-top: 35px; padding: 25px;">
The MLP has a different weight matrix in every layer, the RNN uses the same $\mathbf{W}_{hh}$ again and again!
</div>

---

## BPTT: What Happens Over Many Time Steps?

<div style="font-size: 0.85em;">

<div>
One step back in time is one matrix multiplication, if we write $\odot \, \sigma'(\mathbf{z}_t)$ as a diagonal matrix:
</div>

<div class="formula">
$$
\boldsymbol{\delta}_t = \left[\mathbf{W}_{hh}^\top \boldsymbol{\delta}_{t+1}\right] \odot \sigma'(\mathbf{z}_t) = \textcolor{#E69138}{\text{diag}(\sigma'(\mathbf{z}_t)) \, \mathbf{W}_{hh}^\top} \, \boldsymbol{\delta}_{t+1}
$$
</div>

<div class="fragment" data-fragment-index="1" style="margin-top: 40px;">
From the last time step $T$ all the way back to the first one:

<div class="formula">
$$
\boldsymbol{\delta}_1 = \underbrace{\textcolor{#E69138}{\text{diag}(\sigma'(\mathbf{z}_1)) \, \mathbf{W}_{hh}^\top} \; \textcolor{#E69138}{\text{diag}(\sigma'(\mathbf{z}_2)) \, \mathbf{W}_{hh}^\top} \cdots \textcolor{#E69138}{\text{diag}(\sigma'(\mathbf{z}_{T-1})) \, \mathbf{W}_{hh}^\top}}_{T-1 \text{ times the same } \mathbf{W}_{hh}^\top} \, \boldsymbol{\delta}_T
$$
</div>

</div>

<div class="fragment highlight" data-fragment-index="2" style="margin-top: 60px;">
The error is multiplied by the same $\mathbf{W}_{hh}^\top$ again and again: it can shrink or grow exponentially with the number of time steps!
</div>

</div>

---

## Vanishing and Exploding Gradients

<div style="font-size: 0.8em;">

<div>
How large can the error still be after going back $T-1$ time steps?
<div class="formula" style="padding: 20px 30px; margin: 20px auto;">
$$
\Vert\boldsymbol{\delta}_1\Vert \leq \left(\textcolor{#E69138}{\Vert\mathbf{W}_{hh}\Vert \cdot \max |\sigma'|}\right)^{T-1} \Vert\boldsymbol{\delta}_T\Vert
$$
</div>
where $\Vert\mathbf{W}_{hh}\Vert$ is the largest factor by which $\mathbf{W}_{hh}$ can stretch a vector.
</div>

<div style="display: flex; gap: 50px; margin-top: 45px;">

<div class="fragment" data-fragment-index="1" style="flex: 1;">
<strong>Vanishing</strong>: the error <strong>must</strong> shrink
<div class="formula" style="padding: 20px 30px;">
$$
\begin{aligned}
\textcolor{#E69138}{\Vert\mathbf{W}_{hh}\Vert \cdot \max |\sigma'|} &< 1 \\
\text{e.g. } 0.9^{100} &\approx 0.00003
\end{aligned}
$$
</div>

<ul>
<li>Early time steps hardly contribute to the gradient</li>
<li>The network cannot learn long-term dependencies</li>
<li>Happens easily, as $\sigma'(z) \leq 0.25$ for sigmoid and $\tanh'(z) \leq 1$ for tanh</li>
</ul>

</div>

<div class="fragment" data-fragment-index="2" style="flex: 1;">
<strong>Exploding</strong>: the error <strong>can</strong> grow
<div class="formula" style="padding: 20px 30px;">
$$
\begin{aligned}
\textcolor{#E69138}{\Vert\mathbf{W}_{hh}\Vert \cdot \max |\sigma'|} &> 1 \\
\text{e.g. } 1.1^{100} &\approx 14\,000
\end{aligned}
$$
</div>

<ul>
<li>Parameter updates become extremely large</li>
<li>Training becomes unstable, up to NaN values</li>
<li>Needs large recurrent weights $\mathbf{W}_{hh}$</li>
</ul>

</div>

</div>

</div>

---

## Dealing with Vanishing and Exploding Gradients

<div style="font-size: 0.85em;">

<div>
<strong>Exploding → Gradient Clipping</strong>: limit the gradient magnitude before the parameter update

<div class="formula" style="margin-top: 20px;">
$$
\mathbf{g} \leftarrow \begin{cases}
\mathbf{g} & \text{if } \Vert\mathbf{g}\Vert \leq \theta \\
\theta \cdot \frac{\mathbf{g}}{\Vert\mathbf{g}\Vert} & \text{if } \Vert\mathbf{g}\Vert > \theta
\end{cases}
$$
</div>

where $\mathbf{g}$ is the gradient vector and $\theta$ is the clipping threshold.
</div>

<div class="fragment" data-fragment-index="1" style="margin-top: 70px;">
<strong>Vanishing → Change the architecture</strong>: clipping does not help, the contribution of the early time steps is already gone
</div>

<div class="fragment highlight" data-fragment-index="2" style="margin-top: 60px;">
We need a path through time without repeated multiplication by $\mathbf{W}_{hh}$: LSTM and GRU!
</div>

</div>

---

## Long Short-Term Memory (LSTM) Layers

<div style="font-size: 0.9em;">

- LSTMs are a type of recurrent neural network designed to mitigate the vanishing gradient problem and capture long-term dependencies in sequential data
- They use a memory cell with gating mechanisms (input, forget, output gates) to control information flow and maintain long-term dependencies

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/rnn_to_lstm.png" alt="Different Space Regions" style="width: 87%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

</div>

---

## LSTM: Forget Gate

<div style="font-size: 0.85em;">
<strong>Forget Gate</strong>: Controls how much information from the previous cell state $\mathbf{c}_{t-1}$ is retained in current cell state $\mathbf{c}_t$.
<div class="formula" style="margin-top: 20px;">
$$\mathbf{f}_t = \sigma(\mathbf{W}_{xf} \mathbf{x}_t + \mathbf{W}_{hf} \mathbf{h}_{t-1} + \mathbf{b}_f)$$
</div>
where $\mathbf{f}_t$ is the forget gate vector (values between 0 and 1).
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/lstm_forget_gate.png" alt="Different Space Regions" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

---

## LSTM: Input Gate

<div style="font-size: 0.85em;">
<strong>Input Gate</strong>: Controls how much new information from the current input $\mathbf{x}_t$ and previous hidden state $\mathbf{h}_{t-1}$ is added to the cell state $\mathbf{c}_t$.
<div class="formula" style="margin-top: 20px;">
$$\begin{aligned}
\mathbf{i}_t &= \sigma(\mathbf{W}_{xi} \mathbf{x}_t + \mathbf{W}_{hi} \mathbf{h}_{t-1} + \mathbf{b}_i) \\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_{xc} \mathbf{x}_t + \mathbf{W}_{hc} \mathbf{h}_{t-1} + \mathbf{b}_c)
\end{aligned}$$
</div>
where $\mathbf{i}_t$ is the input gate vector (values between 0 and 1) and $\tilde{\mathbf{c}}_t$ is the candidate cell state.
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/lstm-input-gate.png" alt="Different Space Regions" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

---

## LSTM: Cell State Update

<div style="font-size: 0.85em;">
<strong>Cell State Update</strong>: Combines the previous cell state $\mathbf{c}_{t-1}$ (modulated by forget gate) and the candidate cell state $\tilde{\mathbf{c}}_t$ (modulated by input gate) to form the new cell state $\mathbf{c}_t$.
<div class="formula" style="margin-top: 20px;">
$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
</div>
where $\odot$ denotes element-wise multiplication.
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/lstm-cell-state.png" alt="Different Space Regions" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

---

## LSTM: Output Gate and Hidden State

<div style="font-size: 0.85em;">
<strong>Output Gate and Hidden State</strong>: Controls how much of the cell state $\mathbf{c}_t$ is exposed to the hidden state $\mathbf{h}_t$.
<div class="formula" style="margin-top: 20px;">
$$\begin{aligned}
\mathbf{o}_t &= \sigma(\mathbf{W}_{xo} \mathbf{x}_t + \mathbf{W}_{ho} \mathbf{h}_{t-1} + \mathbf{b}_o) \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}$$
</div>
where $\mathbf{o}_t$ is the output gate vector (values between 0 and 1).
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/lstm-output-gate-hidden-state.png" alt="Different Space Regions" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://github.com/acids-ircam/creative_ml</div>
</div>

---

## LSTM: Summary of Equations

<div style="font-size: 0.85em;">
The complete set of LSTM equations at time step $t$:
<div class="formula" style="margin-top: 20px;">
$$\begin{aligned}
\mathbf{f}_t &= \sigma(\mathbf{W}_{xf} \mathbf{x}_t + \mathbf{W}_{hf} \mathbf{h}_{t-1} + \mathbf{b}_f) \\
\mathbf{i}_t &= \sigma(\mathbf{W}_{xi} \mathbf{x}_t + \mathbf{W}_{hi} \mathbf{h}_{t-1} + \mathbf{b}_i) \\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_{xc} \mathbf{x}_t + \mathbf{W}_{hc} \mathbf{h}_{t-1} + \mathbf{b}_c) \\
\mathbf{o}_t &= \sigma(\mathbf{W}_{xo} \mathbf{x}_t + \mathbf{W}_{ho} \mathbf{h}_{t-1} + \mathbf{b}_o) \\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}$$
</div>

</div>

<div class="fragment image-overlay" style="text-align: center; top: 62%; width: 78%;">
    <strong>PyTorch Documentation</strong>: <a href="https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html" target="_blank">torch.nn.LSTM</a>
</div>

---

## Gated Recurrent Unit (GRU)

<div style="font-size: 0.9em;">

- GRUs are a simplified variant of LSTMs that combine the forget and input gates into a single "update gate"
- They use fewer parameters than LSTMs while maintaining comparable performance
- GRUs have two gates: reset gate and update gate, making them computationally more efficient

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/gru.png" alt="GRU Architecture" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://www.researchgate.net/figure/Gated-Recurrent-Unit-GRU_fig4_328462205</div>
</div>

</div>

---

## GRU: Reset Gate

<div style="font-size: 0.85em;">
<strong>Reset Gate</strong>: Controls how much of the previous hidden state $\mathbf{h}_{t-1}$ should be forgotten when computing the candidate hidden state.
<div class="formula" style="margin-top: 20px;">
$$\mathbf{r}_t = \sigma(\mathbf{W}_{xr} \mathbf{x}_t + \mathbf{W}_{hr} \mathbf{h}_{t-1} + \mathbf{b}_r)$$
</div>
where $\mathbf{r}_t$ is the reset gate vector (values between 0 and 1).
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/gru.png" alt="GRU Architecture" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://www.researchgate.net/figure/Gated-Recurrent-Unit-GRU_fig4_328462205</div>
</div>

---

## GRU: Update Gate

<div style="font-size: 0.85em;">
<strong>Update Gate</strong>: Controls how much of the previous hidden state $\mathbf{h}_{t-1}$ to keep and how much of the candidate hidden state $\tilde{\mathbf{h}}_t$ to add.
<div class="formula" style="margin-top: 20px;">
$$\mathbf{z}_t = \sigma(\mathbf{W}_{xz} \mathbf{x}_t + \mathbf{W}_{hz} \mathbf{h}_{t-1} + \mathbf{b}_z)$$
</div>
where $\mathbf{z}_t$ is the update gate vector (values between 0 and 1).
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/gru.png" alt="GRU Architecture" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://www.researchgate.net/figure/Gated-Recurrent-Unit-GRU_fig4_328462205</div>
</div>

---

## GRU: Candidate Hidden State

<div style="font-size: 0.85em;">
<strong>Candidate Hidden State</strong>: Computes new information that could be added to the hidden state, using the reset gate to selectively forget parts of $\mathbf{h}_{t-1}$.
<div class="formula" style="margin-top: 20px;">
$$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_{xh} \mathbf{x}_t + \mathbf{W}_{hh} (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h)$$
</div>
where $\tilde{\mathbf{h}}_t$ is the candidate hidden state and $\mathbf{r}_t \odot \mathbf{h}_{t-1}$ applies the reset gate to the previous hidden state.
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/gru.png" alt="GRU Architecture" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://www.researchgate.net/figure/Gated-Recurrent-Unit-GRU_fig4_328462205</div>
</div>

---

## GRU: Hidden State Update

<div style="font-size: 0.85em;">
<strong>Hidden State Update</strong>: Combines the previous hidden state $\mathbf{h}_{t-1}$ and candidate hidden state $\tilde{\mathbf{h}}_t$ using the update gate $\mathbf{z}_t$.
<div class="formula" style="margin-top: 20px;">
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$
</div>
where: $(1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1}$ keeps parts of the old hidden state, $\mathbf{z}_t \odot \tilde{\mathbf{h}}_t$ adds parts of the new candidate hidden state
</div>

<div style="text-align: center;">
    <img src="assets/images/05-recurrent_layers/gru.png" alt="GRU Architecture" style="width: 35%; margin-top: 40px;">
    <div class="reference" style="text-align: center; margin-top: 10px;">Source: https://www.researchgate.net/figure/Gated-Recurrent-Unit-GRU_fig4_328462205</div>
</div>

---

## GRU: Summary of Equations

<div style="font-size: 0.85em;">
The complete set of GRU equations at time step $t$:
<div class="formula" style="margin-top: 20px;">
$$\begin{aligned}
\mathbf{r}_t &= \sigma(\mathbf{W}_{xr} \mathbf{x}_t + \mathbf{W}_{hr} \mathbf{h}_{t-1} + \mathbf{b}_r) \\
\mathbf{z}_t &= \sigma(\mathbf{W}_{xz} \mathbf{x}_t + \mathbf{W}_{hz} \mathbf{h}_{t-1} + \mathbf{b}_z) \\
\tilde{\mathbf{h}}_t &= \tanh(\mathbf{W}_{xh} \mathbf{x}_t + \mathbf{W}_{hh} (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h) \\
\mathbf{h}_t &= (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t
\end{aligned}$$
</div>

<div class="fragment appear-vanish image-overlay" data-fragment-index="0" style="text-align: center; top: 42%; width: 78%;">
    <strong>PyTorch Documentation</strong>: <a href="https://pytorch.org/docs/stable/generated/torch.nn.GRU.html" target="_blank">torch.nn.GRU</a>
</div>

<div class="fragment" data-fragment-index="1" style="margin-top: 40px;">

**Key differences from LSTM**:

- No separate cell state — hidden state serves both roles
- Fewer parameters: 3 weight matrices per gate vs. 4 in LSTM
- Update gate implicitly combines forget and input gates: $(1 - \mathbf{z}_t)$ forgets, $\mathbf{z}_t$ adds new info

</div>

</div>

---

## Gates Beyond LSTM and GRU

- Gating mechanisms can be integrated into other architectures, such as convolutional neural networks (CNNs) and transformer models
- Gates help control information flow, improve gradient propagation, and enhance model performance across various tasks
- Examples include attention gates in transformers and gated convolutional layers in CNNs

---

# Python Implementation
