"use strict";

(() => {
  const data = JSON.parse(document.getElementById("page-data").textContent);
  const params = new URLSearchParams(location.search);
  const normalise = value => value.toLowerCase().replace(/\s+/g, "");
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const anchor = (url, text) => {
    const node = element("a", text);
    node.href = url;
    return node;
  };

  if (document.body.dataset.view === "search") {
    const input = document.getElementById("search");
    const results = document.getElementById("search-results");
    const count = document.getElementById("result-count");
    input.value = params.get("q") || "";
    const search = () => {
      const query = normalise(input.value.trim());
      const sources = data.sources.filter(s => !query || s.aliases.some(a => normalise(a).includes(query)));
      const observations = query ? data.observations.filter(o => o.obsid.includes(query) || o.names.some(n => normalise(n).includes(query))) : [];
      results.replaceChildren();
      count.textContent = `${sources.length} sources, ${observations.length} observations`;
      const show = (title, rows, render) => {
        if (!rows.length) return;
        results.append(element("h2", title));
        const list = element("ul");
        rows.forEach(row => { const item = element("li"); render(item, row); list.append(item); });
        results.append(list);
      };
      show("Sources", sources, (item, s) => item.append(anchor(s.url, s.simbad_name), document.createTextNode(` - ${s.obsids.length} observations`)));
      show("Observations", observations, (item, o) => item.append(anchor(o.url, o.obsid), document.createTextNode(` - ${o.names.join(", ")}`)));
      if (!sources.length && !observations.length) results.append(element("p", "No matches"));
    };
    input.addEventListener("input", search);
    document.getElementById("search-form").addEventListener("submit", event => {
      event.preventDefault();
      const url = new URL(location.href);
      url.searchParams.set("q", input.value);
      history.replaceState(null, "", url);
      search();
    });
    search();
  } else {
    const input = document.getElementById("obsids");
    const results = document.getElementById("collection-results");
    const status = document.getElementById("collection-status");
    const show = () => {
      const ids = [...new Set(input.value.split(/[\s,]+/).filter(Boolean))];
      results.replaceChildren();
      const missing = [];
      ids.forEach(id => {
        if (!Object.hasOwn(data, id)) { missing.push(id); return; }
        const section = element("section");
        section.className = "collection-observation";
        const heading = element("h2");
        heading.append(anchor(`observations/${id}.html`, `OBSID ${id}`));
        section.append(heading);
        // Fragments were HTML-escaped by the generator, not read from query parameters.
        const content = element("div");
        content.innerHTML = data[id];
        section.append(content);
        results.append(section);
      });
      status.textContent = `${ids.length - missing.length} observations` + (missing.length ? `; not available: ${missing.join(", ")}` : "");
    };
    input.value = params.getAll("obsid").join(",");
    document.getElementById("collection-form").addEventListener("submit", event => {
      event.preventDefault();
      const url = new URL(location.href);
      url.searchParams.set("obsid", input.value);
      history.replaceState(null, "", url);
      show();
    });
    show();
  }
})();
