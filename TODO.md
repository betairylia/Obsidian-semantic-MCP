1. Rewrite/Refactor the chunker with recursion.
2. Avoid non-empty but short sections, perhaps.
3. Optimize ollama summarizations. Instruct it to preserve names and specialized nouns as is, without translation. Output the sentence ONLY, without any surrounding text. (maybe append "Here I retell the above text in short sentence:" so agent continues)
4. Add also first line (several leading characters) into preview ads.
5. Images often leads to 幻觉 summarizations. Instruct it.
6. So many summarization and image-only texts in semantic search!!
7. Perhaps increase size of UUID? or configurable
8. Summarization doc content via `view_node` should include nodeid (but not for the doc sent to summarization)
9. Append ads on `view_node`
10. Scan for existing links and add to weights. Perhaps use them for training.