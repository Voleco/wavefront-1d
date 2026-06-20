import bibtexparser

# 读取 bib 文件
with open("ref.bib", "r", encoding="utf-8") as bibtex_file:
    bib_database = bibtexparser.load(bibtex_file)

# 使用字典去重（键为文献的 ID）
unique_entries = {}
for entry in bib_database.entries:
    if entry["ID"] not in unique_entries:
        unique_entries[entry["ID"]] = entry

# 将去重后的条目放回 database
bib_database.entries = list(unique_entries.values())

# 保存为新的 bib 文件
with open("ref_clean.bib", "w", encoding="utf-8") as bibtex_out_file:
    bibtexparser.dump(bib_database, bibtex_out_file)
