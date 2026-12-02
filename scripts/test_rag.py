
from bio_rag.pipeline import ask


def main():

    print("\n" + "=" * 60)
    print("BIOINFORMATICS RAG ASSISTANT")
    print("=" * 60)

    print("\nAsk questions about your indexed bioinformatics PDFs.")
    print("Type 'exit' to close the testing session.")

    while True:

        # Receive a question from the user.
        question = input("\nYour question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Testing session closed.")
            break

        if not question:
            print("Please enter a question.")
            continue

        print("\nRetrieving scientific evidence...")

        # Execute the complete RAG pipeline.
        result = ask(question)

        print("\n" + "=" * 60)
        print("GENERATED ANSWER")
        print("=" * 60)

        print(result["answer"])

        print("\nRefused:", result["refused"])

        print("\n" + "=" * 60)
        print("SUPPORTING SOURCES")
        print("=" * 60)

        for source in result["sources"]:

            print(
                f"\n[{source['label']}] "
                f"{source['source']} "
                f"| Page {source['page']}"
            )

            print("\nRetrieved passage:")
            print(source["excerpt"][:400])

        if "error" in result:
            print("\nTechnical error:", result["error"])


if __name__ == "__main__":
    main()
