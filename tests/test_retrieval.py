from types import SimpleNamespace

from src.retrieval import asks_for_collection, retrieve_documents, select_diverse_documents


def document(source: str, text: str):
    return SimpleNamespace(metadata={"source_file": source}, page_content=text)


def test_collection_question_is_detected_in_greek_and_english():
    assert asks_for_collection("Ποιο είναι το θέμα κάθε ΦΕΚ;")
    assert asks_for_collection("What is the topic of each document?")
    assert not asks_for_collection("Τι λέει το ΦΕΚ 262;")


def test_diverse_selection_keeps_one_chunk_per_source_before_duplicates():
    docs = [document("a.pdf", "a1"), document("a.pdf", "a2"), document("b.pdf", "b1")]
    selected = select_diverse_documents(docs, 2)
    assert [doc.metadata["source_file"] for doc in selected] == ["a.pdf", "b.pdf"]


def test_collection_retrieval_covers_all_sources():
    docs = [document("a.pdf", "a"), document("b.pdf", "b"), document("c.pdf", "c")]

    class Store:
        docstore = SimpleNamespace(_dict={str(i): doc for i, doc in enumerate(docs)})

        def similarity_search(self, question, k):
            return docs

    selected = retrieve_documents(Store(), "Ποιο είναι το θέμα κάθε ΦΕΚ;")
    assert {doc.metadata["source_file"] for doc in selected} == {"a.pdf", "b.pdf", "c.pdf"}
