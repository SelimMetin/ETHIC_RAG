# ETHIC_RAG: AI-Based Education and Awareness of Ethical Values

A retrieval-augmented generation (RAG) assistant that helps high school students think through ethical dilemmas privately and without judgment. Its answers are grounded in an official Turkish Ministry of National Education textbook, *Adabımuaşeret* (Bala et al., 2024), rather than in a language model's general knowledge.

**Paper:** Metin, S., & Üstünyer, A. (2026). *Education and Awareness of Ethical Values with Artificial Intelligence.* Proceedings of the 20th International Technology, Education and Development Conference (INTED 2026). https://doi.org/10.21125/inted.2026.1153

**Recognition:** Third place (regional), TÜBİTAK 2204-A High School Students Research Projects Competition, 2025.

---

## Motivation

Students facing an ethical dilemma, such as whether to report a friend for cheating, often have no private place to think it through. Asking a teacher can expose the friend before the student has decided what to do. This assistant gives students a space to explore the values and responsibilities involved, using material that is consistent with what they are taught at school.

## How it works

1. **Document loading:** The textbook PDF is loaded with `PyPDFLoader`.
2. **Chunking:** Text is split into overlapping chunks (800 characters, 250-character overlap) with `RecursiveCharacterTextSplitter`.
3. **Indexing:** Chunks are embedded with OpenAI embeddings and stored in a Chroma vector store.
4. **Retrieval:** For each question, the most relevant chunks are retrieved.
5. **Generation:** GPT-4o-mini (temperature 0) answers using only the retrieved context. If the context does not support an answer, the assistant says it does not have knowledge about that topic.
6. **Interface:** A Chainlit chat interface lets students ask questions.

## Results

See the INTED 2026 paper for full methodology and results. In summary:

- **Retrieval:** Recall@k = 0.96, MRR = 0.92
- **Human evaluation:** 98% of answers rated accurate on 50 ethics questions
- **Student testing:** About thirty students tried the assistant; their feedback led to prompt revisions so that it explores the reasoning behind different choices instead of presenting a single right answer.

An out-of-scope test showed that strong retrieval scores do not guarantee grounded answers: asked about a triangle's interior angles, an earlier version answered "180 degrees" even though its sources did not support it. This motivated the source-only rule in the current prompt.

## Setup

```bash
git clone https://github.com/SelimMetin/ETHIC_RAG.git
cd ETHIC_RAG
pip install -r requirements.txt
cp .env.example .env        # then add your OpenAI API key to .env
```

**Textbook:** The *Adabımuaşeret* textbook is published by the Turkish Ministry of National Education and is not redistributed in this repository. Download it from the Ministry's official sources and save it in the project folder as `adab copy.pdf`.

## Run

```bash
chainlit run app.py
```

Then open the local address shown in the terminal.

## Repository structure

```
app.py            RAG pipeline and Chainlit interface
requirements.txt  Python dependencies
.env.example      Template for the OpenAI API key
public/           Interface logos and theme
.chainlit/        Chainlit configuration
```

## Related work

This project became the starting point for a follow-up study on context-aware RAG for technical troubleshooting: https://github.com/SelimMetin/context-aware-rag-troubleshooting

## Author

Selim Metin, American Collegiate Institute, İzmir, Türkiye
Advisor: Akın Üstünyer
