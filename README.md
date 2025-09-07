# Automatic Text Summarization with TextRank

## Project overview

The goal of this project is to demonstrate a practical implementation of **automatic text summarization**, one of the most popular natural‑language processing (NLP) applications.  In a world saturated with information, the ability to quickly digest long documents is invaluable.  Automatic summarization algorithms condense lengthy articles into concise summaries while preserving the key information.  Extractive methods select important sentences or phrases from the original text, while abstractive methods generate new sentences.  This project implements an **extractive** summarizer using a variant of the **TextRank** algorithm.  TextRank works by building a graph where sentences are nodes, edges represent similarity between sentences, and a ranking algorithm (similar to PageRank) identifies the most important sentences to include in the summary.

> **Why summarization?**  Summarization is one of the top trending NLP project ideas for 2025 according to several industry‑focused articles.  ProjectPro’s list of NLP projects notes that automatic text summarization is an important capability, allowing systems to rank sentences by significance and generate concise summaries using methods such as extractive algorithms and pre‑trained language models.  Fynd Academy highlights that summarization condenses lengthy documents while preserving key information and is valuable for quickly understanding large volumes of text in research, journalism and productivity contexts.  Given the growing volume of textual data and demand for faster information consumption, summarization is a highly relevant skill for any data scientist or NLP engineer.

## Repository structure

```
nlp_summarization_project/
├── data/
│   └── sample_article.txt       # Example article used to demonstrate the summarizer
├── src/
│   ├── __init__.py
│   ├── text_summarizer.py       # Core implementation of the TextRank summarizer
│   └── main.py                  # Command‑line interface to run the summarizer
├── requirements.txt            # Python package dependencies
├── LICENSE                     # MIT License
└── README.md                   # This file
```

## Installation

1. Clone this repository or download the zip file from GitHub.

2. (Optional) Create and activate a Python virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

The summarization script reads a text file, applies the TextRank algorithm, and outputs a summary containing the top ranked sentences.  You can use the provided sample article or supply your own text file.

### Summarize the sample article

```bash
python -m src.main --input data/sample_article.txt --output summary.txt --num_sentences 3
```

Arguments:

* `--input`: path to a plain‑text file containing the document to summarise.
* `--output`: (optional) path where the summary will be saved.  If omitted, the summary is printed to stdout.
* `--num_sentences`: (optional) number of top ranked sentences to include in the summary.  Defaults to 3.

### Use as a library

You can import the `TextRankSummarizer` class and call `summarize()` directly in your own Python code:

```python
from src.text_summarizer import TextRankSummarizer

text = open("data/sample_article.txt", encoding="utf-8").read()
summarizer = TextRankSummarizer()
# Get a summary consisting of the top 3 sentences
summary_sentences = summarizer.summarize(text, top_n=3)
for sent in summary_sentences:
    print(sent)
```

## Implementation details

The core of the project is implemented in `src/text_summarizer.py`.  The key steps are:

1. **Sentence segmentation:** The document is split into sentences using a simple regular expression.  This avoids external dependencies and works reasonably well for English text.
2. **TF–IDF representation:** Each sentence is converted into a TF–IDF vector using scikit‑learn’s `TfidfVectorizer`.  Stop words are filtered using a static list built into the module.
3. **Similarity graph:** A pairwise cosine similarity matrix is computed between all sentences.  The matrix is row‑normalised to form a stochastic graph where edges represent sentence similarity.
4. **PageRank:** A power‑iteration algorithm computes a PageRank vector over the graph.  Sentences with high PageRank scores are considered more central/important.
5. **Sentence selection:** The top `k` sentences ranked by PageRank are returned as the summary, preserving their original order.

This implementation does not rely on external corpora (no downloading of NLTK resources) and therefore runs entirely offline.  It is suitable for small to medium‑sized documents.

## Sample results

The sample article (`data/sample_article.txt`) contains a short overview of NLP trends, compiled from publicly available sources.  Running the summarizer with `--num_sentences 3` produces the following summary:

```
Natural Language Processing (NLP) is an interdisciplinary field focused on enabling machines to understand and generate human language.  With the rise of digital communication, NLP has become integral to modern AI technology.  According to recent industry analyses, the global NLP market is projected to grow rapidly, with industries like business & legal services and media & entertainment leading adoption.  Projects such as sentiment analysis, chatbots, topic identification, automatic text summarization, grammar autocorrectors and spam classification are recommended for beginners wanting to practise NLP techniques.
Automatic text summarization condenses lengthy documents into concise summaries by ranking sentences based on their significance.  Extractive approaches select important sentences from the original text, while abstractive methods generate new sentences to convey the main ideas.  Cosine similarity and PageRank are common techniques for identifying key sentences in extractive summarization.
This project implements an extractive summarizer using TextRank with TF–IDF and cosine similarity.  The algorithm builds a similarity graph of sentences and uses a PageRank‑like method to rank them.  The top ranked sentences form the summary, allowing users to quickly grasp the essence of the document without reading it in full.
```

## Contributing

Contributions are welcome!  Feel free to open issues or submit pull requests to improve the summarizer, add features such as lemmatisation, sentence position weighting, or support for multiple languages.

## License

This project is licensed under the MIT License.  See the `LICENSE` file for details.