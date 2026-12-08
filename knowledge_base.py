def build_knowledge_base(chunks, source_name):
    knowledge_base = []

    for index, chunk in enumerate(chunks, start=1):

        knowledge_base.append({
            "id": index,
            "text": chunk["text"],
            "source": source_name,
            "page": chunk["page"]
        })

    return knowledge_base