# MicroGPT Inference Engine

O MicroGPT Inference Engine implementa, em Python e NumPy, a inferência autorregressiva de um pequeno decodificador da família GPT. O motor carrega vocabulário, configuração e pesos `float32` validados de um checkpoint `.npz`. A partir de um texto inicial, o modelo realiza o *prefill* do contexto e gera os próximos caracteres de forma incremental usando **KV Cache** por camada, preservando a máscara causal para que cada posição use apenas o contexto até ela.

A atenção causal escalada possui uma implementação opcional em C11 (`microgpt/attention.c`), compartilhando o mesmo contrato de *prefill* e decodificação incremental com KV Cache do backend NumPy. O modo automático (`--backend auto`) usa o kernel em C quando a biblioteca nativa compatível está disponível e recorre ao NumPy nos demais casos. A suíte de testes valida paridade numérica contra um oráculo em `float64`, equivalência entre geração com e sem KV Cache, paridade entre os backends NumPy e C, tokenização, checkpoints e fallback de compilador — executada automaticamente via GitHub Actions em Linux e Windows.

O checkpoint de demonstração é gerado localmente com a projeção de saída ajustada a duas frases. O modelo reproduz essas frases a partir dos respectivos prefixos, gerando `MicroGPT: ola, mundo!` e `MiniApps: viva o codigo!`. O vocabulário de texto se limita aos caracteres das duas frases; outros prompts válidos podem gerar texto incoerente.

O [guia de uso](docs/USO.md) descreve como gerar o checkpoint, executar a demonstração, compilar a atenção em C e rodar testes e lint localmente.
