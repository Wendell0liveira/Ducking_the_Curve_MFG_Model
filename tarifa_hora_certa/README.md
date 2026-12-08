# Da geração à flexibilidade

Abra o repositório no VS Code e edite os arquivos em `tarifa_hora_certa/secoes/`.
Cada arquivo corresponde a uma seção da nota. O título e a linha de abertura ficam
em `secoes/01-expansao-solar.tex`. As legendas ficam no texto, ao lado de cada figura.

- `main.tex` reúne as seções e define as quebras de página.
- `figuras/` contém os PDFs vetoriais e os valores calculados para as legendas. Da raiz do repositório, rode `python tarifa_hora_certa/figuras/gerar_comparacoes.py` para regenerá-los com a campanha `results/simulations/paper_cemig_q2_restored_20261130/`.
- `referencias.tex` reúne as referências numeradas.
- `estilo.tex` concentra a formatação.
- `main.pdf` é o PDF da nota.

Com o LaTeX Workshop, use a receita **pdflatex only** do repositório. Pelo terminal,
rode o comando abaixo dentro desta pasta. As figuras e referências são compiladas
junto com o texto pelo pdfLaTeX.

```powershell
pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error main.tex
```
