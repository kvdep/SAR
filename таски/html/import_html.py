# /// script
# requires-python = ">=3.10"
# dependencies = ["beautifulsoup4>=4.13", "markdownify>=1.2", "requests>=2.32"]
# ///
"""Import a Pandoc HTML document into Outline."""

import argparse
import hashlib
import json
import mimetypes
import os
import re
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from markdownify import MarkdownConverter


@dataclass
class Page:
    key: str
    title: str
    parent: str | None
    nodes: list = field(default_factory=list)
    children: list = field(default_factory=list)
    assets: dict = field(default_factory=dict)
    markdown: str = ""


class Converter(MarkdownConverter):
    def convert_td(self, el, text, parent_tags):
        text = text.strip().replace("\n", " ").replace("|", r"\|")
        return f" {text} |"

    convert_th = convert_td

    def convert_br(self, el, text, parent_tags):
        return " ↵ " if el.find_parent(["td", "th"]) else "  \n"


def plain_title(node):
    return " ".join(node.get_text().split())


def link_label(title):
    return title.replace("[", r"\[").replace("]", r"\]")


def document_title(title):
    return title if len(title) <= 100 else title[:99].rstrip() + "…"




def make_pages(soup):
    body = soup.body or soup
    title = body.find("h1")
    root = Page("root", plain_title(title) if title else "Imported HTML", None)
    pages = [root]
    anchors = {}
    linked_ids = {unquote(a["href"][1:]) for a in body.select("a[href^='#']") if a.get_text(strip=True)}
    heading_levels = {f"h{level}": level for level in range(1, 7)}

    def visit(node, page):
        if isinstance(node, NavigableString):
            if str(node).strip():
                page.nodes.append(str(node))
            return
        if node.name in {"script", "style", "noscript"}:
            return
        if not isinstance(node, Tag):
            return
        heading = node.find(list(heading_levels), recursive=False) if node.name == "section" else None
        if heading and (heading_levels[heading.name] <= 2 or node.get("id") in linked_ids):
            key = node.get("id") or f"section-{len(pages)}"
            child = Page(key, plain_title(heading), page.key)
            page.children.append(child.key)
            pages.append(child)
            for ident in (node.get("id"), heading.get("id")):
                if ident:
                    anchors[ident] = child.key
            for item in node.children:
                if item is not heading:
                    visit(item, child)
            return
        if node.name == "section":
            if node.get("id"):
                anchors[node["id"]] = page.key
            for item in node.children:
                visit(item, page)
            return
        if node.name in {"main", "body"}:
            for item in node.children:
                visit(item, page)
            return
        for item in [node, *node.find_all(id=True)]:
            if item.get("id"):
                anchors[item["id"]] = page.key
        for row in node.select("tr[id]"):
            key = row["id"]
            if key not in linked_ids:
                continue
            table = row.find_parent("table")
            header = table.find("thead")
            first_cell = row.find(["td", "th"])
            title = plain_title(first_cell) if first_cell else key
            entry = Page(key, title, page.key)
            entry.nodes.append(f"<table>{header or ''}<tbody>{row}</tbody></table>")
            page.children.append(key)
            pages.append(entry)
            anchors[key] = key
        page.nodes.append(str(node))

    for node in body.children:
        if getattr(node, "name", None) == "header" and title:
            title.extract()
        visit(node, root)
    return pages, anchors


FORMULA = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.S)


def convert_page(page, anchors, source, counters, diagrams):
    soup = BeautifulSoup("".join(page.nodes), "html.parser")
    replacements = {}

    def reserve(value):
        token = f"OUTLINEPLACEHOLDER{len(replacements):06d}END"
        replacements[token] = value
        return token

    for node in soup.select("script, style, noscript"):
        node.decompose()
    for node in soup.find_all(string=FORMULA):
        if node.find_parent(["script", "style", "pre", "code", "svg"]):
            continue

        def formula(match):
            counters["formulas"] += 1
            value = (match[1] if match[1] is not None else match[2]).strip()
            if node.find_parent(["td", "th"]):
                return reserve("$" + value.replace("\n", " ").replace("|", r"\|") + "$")
            if match[1] is not None:
                return reserve("$" + value.replace("\n", " ") + "$")
            return reserve("\n\n$$\n" + value + "\n$$\n\n")

        node.replace_with(FORMULA.sub(formula, str(node)))

    for link in soup.select("a[href^='#']"):
        if not link.get_text(strip=True):
            link.decompose()
            continue
        target = unquote(link["href"][1:])
        if target in anchors:
            counters["internal links"] += 1
            link["href"] = f"https://outline-import.invalid/page/{quote(anchors[target], safe='')}"
        else:
            counters["unresolved links"] += 1
            link.unwrap()

    for svg in soup.find_all("outline-svg"):
        name = f"diagram-{svg['data-index']}.svg"
        page.assets[name] = (diagrams[int(svg["data-index"])].encode(), "image/svg+xml")
        svg.replace_with(reserve(f"\n\n![{name}](https://outline-import.invalid/asset/{quote(name)})\n\n"))
        counters["svg"] += 1

    for image in soup.find_all("img"):
        src = image.get("src", "")
        if urlsplit(src).scheme in {"http", "https"}:
            continue
        path = (source.parent / unquote(src)).resolve()
        if not path.is_relative_to(source.parent.resolve()) or not path.is_file():
            counters["missing images"] += 1
            image.replace_with(f"[Изображение отсутствует: {src}]")
            continue
        name = f"{len(page.assets) + 1}-{path.name}"
        page.assets[name] = (path.read_bytes(), mimetypes.guess_type(path)[0] or "application/octet-stream")
        image["src"] = f"https://outline-import.invalid/asset/{quote(name)}"

    counters["tables"] += len(soup.find_all("table"))
    markdown = Converter(heading_style="ATX", bullets="-", escape_asterisks=True).convert_soup(soup)
    for token, value in replacements.items():
        markdown = markdown.replace(token, value)
    page.markdown = markdown.strip()


class Outline:
    def __init__(self, base, token):
        self.base = base.rstrip("/")
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def call(self, endpoint, **payload):
        for attempt in range(5):
            response = self.session.post(f"{self.base}/api/{endpoint}", json=payload, timeout=60)
            if response.status_code != 429:
                break
            time.sleep(float(response.headers.get("Retry-After", "60")))
        if not response.ok:
            raise RuntimeError(f"{endpoint}: HTTP {response.status_code}: {response.text[:500]}")
        return response.json()["data"]

    def upload(self, doc_id, name, content, mime):
        data = self.call("attachments.create", name=name, documentId=doc_id, size=len(content), contentType=mime)
        if data.get("mode") == "put":
            response = requests.put(data["url"], data=content, headers=data["headers"], timeout=120)
        else:
            response = requests.post(data["uploadUrl"], data=data["form"], files={"file": (name, content, mime)}, timeout=120)
        response.raise_for_status()
        return urljoin(self.base, data["attachment"]["url"])


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def import_pages(api, pages, parent, state_path, fingerprint):
    parent_doc = api.call("documents.info", id=parent)
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "source": fingerprint, "parent": parent_doc["id"], "base": api.base, "pages": {}, "assets": {}
    }
    if (state["source"], state["parent"], state["base"]) != (fingerprint, parent_doc["id"], api.base):
        raise RuntimeError("State belongs to another import.")
    documents = state["pages"]
    titles = {page.key: page.title for page in pages}
    for page in pages:
        if page.key in documents:
            continue
        digest = hashlib.sha256(f"{api.base}/{parent_doc['id']}/{fingerprint}/{page.key}".encode()).digest()
        doc_id = str(uuid.UUID(bytes=digest[:16], version=4))
        doc_parent = documents[page.parent]["id"] if page.parent else parent_doc["id"]
        index = next((item.children.index(page.key) for item in pages if item.key == page.parent), 0)
        try:
            doc = api.call("documents.create", id=doc_id, title=document_title(page.title), text="", parentDocumentId=doc_parent, publish=True, fullWidth=True, index=index)
        except RuntimeError as error:
            try:
                doc = api.call("documents.info", id=doc_id)
            except RuntimeError:
                raise error
            if doc.get("parentDocumentId") != doc_parent or doc["title"] != document_title(page.title):
                raise RuntimeError("Existing document does not match the import.")
        documents[page.key] = {"id": doc["id"], "url": urljoin(api.base, doc["url"])}
        save_state(state_path, state)
        print(f"Created: {page.title}", flush=True)

    for page in pages:
        doc = documents[page.key]
        if doc.get("complete"):
            continue
        text = page.markdown
        if document_title(page.title) != page.title:
            text = f"# {page.title}\n\n{text}"
        text = re.sub(r"https://outline-import\.invalid/page/([^\s)]+)",
                      lambda match: documents[unquote(match[1])]["url"], text)
        for name, (content, mime) in page.assets.items():
            asset_key = f"{page.key}/{name}"
            if asset_key not in state["assets"]:
                state["assets"][asset_key] = api.upload(doc["id"], name, content, mime)
                save_state(state_path, state)
            text = text.replace(f"https://outline-import.invalid/asset/{quote(name)}", state["assets"][asset_key])
        if page.children:
            text += "\n\n" + "\n".join(
                f"- [{link_label(titles[child])}]({documents[child]['url']})"
                for child in page.children
            )
        api.call("documents.update", id=doc["id"], text=text)
        verified = api.call("documents.info", id=doc["id"])
        if text.strip() and not verified.get("text", "").strip():
            raise RuntimeError(f"Empty content after update: {page.title}")
        doc["complete"] = True
        save_state(state_path, state)
        print(f"Verified: {page.title}", flush=True)
    print(documents["root"]["url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--url", default="https://wiki.194.113.34.124.nip.io")
    parser.add_argument("--parent", default="Qi6FmstPcw")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(__file__).with_name(".env.import"))
    parser.add_argument("--state", type=Path, default=Path("outline-import-state.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.html.resolve()
    raw = source.read_bytes()
    diagrams = []

    def preserve_svg(match):
        index = len(diagrams)
        diagrams.append(match.group(0))
        return f'<outline-svg data-index="{index}"></outline-svg>'

    html = re.sub(r"<svg\b[^>]*>.*?</svg\s*>", preserve_svg, raw.decode("utf-8-sig"), flags=re.I | re.S)
    pages, anchors = make_pages(BeautifulSoup(html, "html.parser"))
    counters = Counter()
    for page in pages:
        convert_page(page, anchors, source, counters, diagrams)
        if len(page.markdown.encode()) > 350 * 1024:
            raise RuntimeError(f"Page exceeds the safe size: {page.title}")
    print(f"Pages: {len(pages)}; largest: {max(len(p.markdown.encode()) for p in pages):,} bytes")
    print(dict(counters))
    if counters["unresolved links"]:
        raise RuntimeError("Source contains unresolved internal links.")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for index, page in enumerate(pages):
            (args.output / f"{index:03d}.md").write_text(f"# {page.title}\n\n{page.markdown}", encoding="utf-8")
    if args.dry_run:
        return
    token = args.token_file.read_text().strip() if args.token_file else os.environ.get("OUTLINE_API_TOKEN")
    if not token and args.env_file.is_file():
        for line in args.env_file.read_text().splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == "API_KEY":
                token = value.strip().strip("'\"")
                break
    if not token:
        parser.error("Set OUTLINE_API_TOKEN, API_KEY in .env.import, or use --token-file.")
    import_pages(Outline(args.url, token), pages, args.parent, args.state, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, requests.RequestException) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
