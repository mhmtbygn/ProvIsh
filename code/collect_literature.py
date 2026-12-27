"""Evidence graphs of published gene-regulation claims with an experimental label.

Belikov, Rzhetsky and Evans (Nat. Mach. Intell. 4 (2022) 445) compared claims of the form "gene U activates (inhibits)
gene D" in two collections of extracted statements, GeneWays and Literome, with the LINCS L1000 experiments, in which
the expression of D was measured after a perturbation of U.  Their release gives, per gene pair, the mean experimental
response pi between 0 and 1 (0.5: none), and the reference lists of the articles.  This script joins the statements of the
two collections, the reference lists and pi.  An article is a leg; a reference that two or more legs cite, or a leg that
another leg cites, is a shared input.

usage: python collect_literature.py GENEWAYS.csv LITEROME_FOLDER RELEASE_FOLDER HGNC.tsv
       writes data/literature_claims.npz.  No text of any article is stored.
"""
import csv
import os
import sys

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
POSITIVE = {"activate", "stimulate", "induce", "increase", "enhance", "promote", "up-regulate", "upregulate", "elevate", "augment", "potentiate", "trigger",
            "express", "produce", "generate", "lead to", "result in", "cause", "transactivate", "amplify", "facilitate", "accelerate", "stabilize", "restore", "elicit"}
NEGATIVE = {"inhibit", "suppress", "repress", "block", "reduce", "decrease", "down-regulate", "downregulate", "prevent", "attenuate", "abolish", "antagonize",
            "impair", "diminish", "abrogate", "inactivate", "silence", "lower", "limit", "destabilize", "counteract", "degrade", "eliminate", "deplete"}


def symbols(path):
    """Gene symbols, former symbols and aliases to Entrez numbers; an approved symbol wins over an alias."""
    table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    entrez = next(c for c in table.columns if c.startswith("NCBI Gene ID"))
    out = {}
    for column in ("Alias symbols", "Previous symbols"):
        for names, number in zip(table[column], table[entrez]):
            for name in names.split(","):
                if name.strip() and number:
                    out.setdefault(name.strip().lower(), int(number))
    for name, number in zip(table["Approved symbol"], table[entrez]):
        if number:
            out[name.lower()] = int(number)
    return out


def geneways(path, gene):
    g = pd.read_csv(path, usecols=["negative", "upstream", "actiontype", "downstream", "pmid"], dtype=str)
    sign = g.actiontype.str.lower().map(lambda a: 1 if a in POSITIVE else -1 if a in NEGATIVE else 0)
    g["sign"] = sign * np.where(g.negative == "1", -1, 1)
    g["up"], g["down"] = g.upstream.str.lower().map(gene), g.downstream.str.lower().map(gene)
    return g[g.sign != 0]


def literome(folder, gene):
    g = pd.read_csv(os.path.join(folder, "pathway-extraction.txt"), sep="\t", dtype=str, quoting=csv.QUOTE_NONE, on_bad_lines="skip")
    g["sign"] = g["Regulation Type"].map({"Positive_regulation": 1, "Negative_regulation": -1})
    name = lambda column: column.str.split(":").str[2].str.lower().map(gene)                       # noqa: E731
    g["up"], g["down"], g["pmid"] = name(g["Cause"]), name(g["Theme"]), g["PMID"]
    return g[g.sign.notna()]


def main(path_geneways, folder_literome, release, path_genes):
    gene = symbols(path_genes)
    wos = pd.read_csv(os.path.join(release, "pmid_wosid.csv.gz"), index_col=0)
    wos = dict(zip(wos.pmid.astype(int), wos.wos_id))
    cited = pd.read_csv(os.path.join(release, "wos_citations.csv.gz"), index_col=0)
    references = cited.groupby("wos_id").uid.agg(set).to_dict()
    out = {}
    for source, statements, table in (("GeneWays", geneways(path_geneways, gene), "fig2/a/gw_mu_pi.csv"), ("Literome", literome(folder_literome, gene), "ed9/a/lit_mu_pi.csv")):
        labels = pd.read_csv(os.path.join(release, table))
        labels.columns = ["up", "down", "pi", "mu"]
        s = statements.dropna(subset=["up", "down", "pmid"])
        s = s[s.pmid.str.isdigit()]
        s = s.assign(up=s.up.astype(int), down=s.down.astype(int), pmid=s.pmid.astype(int))
        # one vote per article and pair: the sign of the majority of its statements
        votes = s.groupby(["up", "down", "pmid"]).sign.sum().reset_index()
        votes = votes[votes.sign != 0]
        votes["sign"] = np.sign(votes.sign).astype(int)
        m = votes.merge(labels, on=["up", "down"])
        ours = m.groupby(["up", "down"]).agg(mean=("sign", lambda v: (v > 0).mean()), mu=("mu", "first"), n=("sign", "size"))
        print(source, "labelled pairs", len(labels), "pairs with a vote", len(ours), "correlation of our mean vote with the released one", round(float(np.corrcoef(ours["mean"], ours.mu)[0, 1]), 3),
              "pairs with 2+ articles", int((ours.n > 1).sum()))
        for k, column in (("up", "up"), ("down", "down"), ("pmid", "pmid"), ("sign", "sign"), ("pi", "pi")):
            out[f"{source}|{k}"] = m[column].to_numpy()
        # shared references: every pair of legs of one claim
        pair, a, b, common, direct = [], [], [], [], []
        size = np.array([len(references.get(wos.get(p), ())) for p in m.pmid])
        out[f"{source}|references"] = size
        for q, (_, rows) in enumerate(m.groupby(["up", "down"]).indices.items()):
            for i, r in enumerate(rows):
                for t in rows[i + 1:]:
                    wa, wb = wos.get(m.pmid.iloc[r]), wos.get(m.pmid.iloc[t])
                    ra, rb = references.get(wa, set()), references.get(wb, set())
                    link = (wa in rb) or (wb in ra) if wa and wb else False
                    n = len(ra & rb)
                    if n or link:
                        pair.append(q), a.append(r), b.append(t), common.append(n), direct.append(link)
        out.update({f"{source}|a": np.array(a), f"{source}|b": np.array(b), f"{source}|common": np.array(common), f"{source}|direct": np.array(direct)})
        # incidence of legs and references that at least two legs of the claim cite
        leg, reference, code = [], [], {}
        for _, rows in m.groupby(["up", "down"]).indices.items():
            count = {}
            for r in rows:
                w = wos.get(m.pmid.iloc[r])
                for u in references.get(w, set()) | ({w} if w else set()):
                    count.setdefault(u, []).append(r)
            for u, users in count.items():
                if len(users) > 1:
                    c = code.setdefault(u, len(code))
                    leg.extend(users), reference.extend([c] * len(users))
        out[f"{source}|leg"], out[f"{source}|reference"] = np.array(leg), np.array(reference)
        print(source, "votes", len(m), "with references", float((size > 0).mean()), "linked pairs of articles", len(a), "leg-reference edges", len(leg))
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, "literature_claims.npz"), **out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
