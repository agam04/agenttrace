"""Trace a multi-step agent workflow with nested spans."""

from agentrace import configure, tracer

configure(export="console")


def search_docs(query: str) -> list[str]:
    """Simulated document retrieval."""
    return [
        f"Policy document: {query} — found 3 relevant items.",
        "Order tracking: estimated delivery in 2-3 business days.",
    ]


def run_agent(user_query: str) -> str:
    """Multi-step customer support agent with tracing."""
    with tracer.start_trace("support_agent", input=user_query) as t:
        # Step 1: Classify intent
        with t.span("classify_intent", span_type="LLM", model="gpt-4o") as s:
            intent = "order_status"
            s.set_output(intent)
            s.set_tokens(input=45, output=8)
            s.set_cost(0.0003)
            s.add_event("classification_done", intent=intent, confidence=0.97)

        # Step 2: Retrieve relevant context
        with t.span("search_knowledge_base", span_type="RETRIEVAL") as s:
            docs = search_docs(intent)
            s.set_output(docs)
            s.add_event("retrieved", doc_count=len(docs))

        # Step 3: Generate final response
        with t.span("generate_response", span_type="LLM", model="gpt-4o") as s:
            answer = (
                f"Based on our records, your order is currently in transit. "
                f"Estimated delivery: 2-3 business days. "
                f"You can track it at: https://example.com/track"
            )
            s.set_output(answer)
            s.set_tokens(input=320, output=62)
            s.set_cost(0.0021)

        t.set_output(answer)
    return answer


if __name__ == "__main__":
    answer = run_agent("Where is my order #12345?")
    print(f"\nAgent answer: {answer}")
