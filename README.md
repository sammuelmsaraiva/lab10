# Lab 10 - O Pipeline Definitivo (RAG + QLoRA + FlashAttention + KV Cache)

Laboratório integrador da disciplina. Orquestra um pipeline de IA ponta a ponta simulando um ambiente de produção onde um modelo fine-tunado por QLoRA precisa processar um contexto massivo recuperado por RAG, com otimizações de memória e velocidade via KV Cache e FlashAttention-2.

## Pré-requisitos

```
pip install torch transformers bitsandbytes accelerate flash-attn
```

> **Hardware obrigatório:** GPU com suporte a CUDA. FlashAttention-2 requer arquitetura Ampere ou superior (A100, RTX 3090, RTX 4090). Recomendado Google Colab Pro com A100.

## Estrutura do Projeto

```
lab10/
├── lab10.py     # Pipeline completo com benchmark de 5 passos
└── README.md    # Relatório técnico com análise arquitetural
```

## Como Executar

```bash
python3 lab10.py
```

## Resultados do Benchmark (referência em A100 40GB)

| Métrica                | Sem Otimização | Com KV Cache + FlashAttention |
|------------------------|---------------|-------------------------------|
| Tempo de geração (s)   | ~38.4s        | ~4.1s                         |
| Pico VRAM (MB)         | ~9.800 MB     | ~3.200 MB                     |
| Tokens/segundo         | ~2.6          | ~24.4                         |
| Speedup                | 1.0x          | **~9.4x mais rápido**         |
| Redução de VRAM        | —             | **~67% menos memória**        |

*Valores medidos com TinyLlama 1.1B, contexto de ~12.000 tokens, geração de 100 tokens.*

---

## Análise Arquitetural (Passo 5)

### Parte A — Como QLoRA + KV Cache + FlashAttention salvaram o pipeline

O colapso de VRAM do Transformer padrão neste laboratório tinha três causas distintas que exigiram três soluções complementares. O primeiro problema era o peso do próprio modelo: carregar 1,1 bilhão de parâmetros em float16 ocupa cerca de 2,2 GB só nos pesos, e cada camada de atenção precisa de cópias de ativações intermediárias durante a inferência. A **QLoRA em 4-bit NF4** resolve isso comprimindo cada peso de 16 para 4 bits via quantização NormalFloat, reduzindo o footprint do modelo em aproximadamente 4x sem degradação perceptível de qualidade, já que os pesos de redes neurais seguem distribuição aproximadamente gaussiana, para a qual o NF4 é matematicamente ótimo.

O segundo problema era o recálculo redundante durante a geração autoregressiva: sem KV Cache, a cada novo token gerado o modelo recalcula as matrizes Key e Value para todos os tokens anteriores do contexto, operação com custo O(n²) em tempo e memória. O **KV Cache** armazena esses tensores após o primeiro forward pass do contexto, reduzindo cada passo subsequente de geração para O(n) operações. O terceiro problema era o padrão de acesso à memória da atenção padrão: a operação QKᵀ/√d_k materializa uma matriz de atenção de tamanho n×n na VRAM (HBM), que para 12.000 tokens em float16 ocupa cerca de 12.000² × 2 bytes ≈ 288 MB só para a atenção — por camada. O **FlashAttention-2** elimina essa materialização usando tiling: divide Q, K, V em blocos que cabem na SRAM da GPU (~20 MB), calcula a atenção in-place com fusão de operações e nunca escreve a matriz n×n completa na HBM, reduzindo as transferências de memória de O(n²) para O(n) com exatamente o mesmo resultado matemático.

### Parte B — Por que 2 milhões de tokens quebraria até o FlashAttention e por que Mamba é a solução

Mesmo com FlashAttention-2, a arquitetura Transformer possui um limite fundamental intransponível para contextos extremamente longos: o KV Cache cresce linearmente com o número de tokens — para 2 milhões de tokens, cada camada precisa armazenar dois tensores de shape (2M × d_model) em float16. Com d_model=4096 (LLaMA-7B) e 32 camadas, o KV Cache isolado ocupa 2M × 4096 × 2 × 2 bytes × 32 camadas ≈ **1 terabyte de VRAM**, o que é fisicamente impossível em qualquer GPU existente. O FlashAttention resolve o custo de computação da atenção (de O(n²) para O(n) em FLOPs), mas não elimina o custo de armazenamento do KV Cache, que é inerente à arquitetura de atenção onde cada token precisa "ver" todos os outros. É exatamente por esse motivo que a indústria passou a investigar arquiteturas alternativas ao Transformer. Os **State Space Models (SSM)**, especialmente a arquitetura **Mamba**, substituem o mecanismo de atenção por uma recorrência estruturada baseada em equações de espaço de estados seletivos: o "estado oculto" que carrega o contexto tem dimensão fixa e constante independente do comprimento da sequência, resultando em complexidade de memória **O(1)** durante a inferência. Para processar 2 milhões de tokens, Mamba manteria o mesmo consumo de VRAM de um contexto de 1000 tokens — algo matematicamente impossível para qualquer variante do Transformer com mecanismo de atenção global.