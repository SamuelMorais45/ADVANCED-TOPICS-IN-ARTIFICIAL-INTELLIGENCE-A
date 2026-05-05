# ADVANCED-TOPICS-IN-ARTIFICIAL-INTELLIGENCE-A
Assessment activity for the course Advanced Topics in Artificial Intelligence A

## Pré-requisitos

1. É necessária uma chave de API do **W&B (Weights & Biases)** para avançar nos próximos passos.
2. Preferencialmente, crie um arquivo `.env` na raiz do projeto e insira a sua chave nele.

## Como Rodar

O arquivo `Makefile` possui todos os processos necessários para rodar a aplicação. Ao executar os comandos do Makefile, ele identificará o seu Sistema Operacional (SO) e criará uma pasta `venv` no projeto automaticamente.

### `make install`
Cria o ambiente virtual e instala as dependências do arquivo `requirements.txt`.

### `make run`
Roda o projeto.

### `make clean`
Apaga dados temporários e o cache do projeto.

### `make all`
Faz o fluxo completo, executando o `make install` seguido do `make run`.

