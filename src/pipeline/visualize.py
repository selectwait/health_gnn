import json
import os
import argparse

def generate_html(input_jsonl, output_html):
    # Read the first line (since we are using small_part.md, it's all in one line/chunk)
    with open(input_jsonl, 'r') as f:
        data = json.loads(f.readline())
        
    nodes = data.get("nodes", [])
    edges = data.get("links", data.get("edges", [])) # Handle both keys just in case
    
    # Format edges for D3 (source, target)
    formatted_edges = []
    for e in edges:
        formatted_edges.append({
            "source": e.get("source_id", e.get("source")),
            "target": e.get("target_id", e.get("target")),
            "relation": e.get("relation_type", ""),
            "context": e.get("context_snippet", "")
        })

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Knowledge Graph Visualization</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            overflow: hidden;
            background-color: #1e1e1e;
            color: #d4d4d4;
        }}
        
        #graph-container {{
            width: 100vw;
            height: 100vh;
        }}
        
        .node circle {{
            stroke: #333;
            stroke-width: 1.5px;
            cursor: pointer;
        }}
        
        .node text {{
            font-size: 12px;
            fill: #fff;
            pointer-events: none;
            text-shadow: 1px 1px 2px #000;
        }}
        
        .link {{
            stroke: #555;
            stroke-opacity: 0.6;
            stroke-width: 1.5px;
        }}
        
        .link-label {{
            font-size: 10px;
            fill: #aaa;
            pointer-events: none;
        }}

        #tooltip {{
            position: absolute;
            opacity: 0;
            background-color: rgba(30, 30, 30, 0.95);
            border: 1px solid #555;
            border-radius: 6px;
            padding: 12px;
            pointer-events: none;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
            max-width: 300px;
            z-index: 10;
            transition: opacity 0.2s;
        }}
        
        #tooltip h3 {{
            margin: 0 0 8px 0;
            color: #569cd6;
            font-size: 16px;
            border-bottom: 1px solid #444;
            padding-bottom: 4px;
        }}
        
        .tooltip-row {{
            margin-bottom: 6px;
            font-size: 13px;
            line-height: 1.4;
        }}
        
        .tooltip-label {{
            font-weight: bold;
            color: #9cdcfe;
        }}
        
        .category-badge {{
            display: inline-block;
            padding: 2px 6px;
            border-radius: 10px;
            font-size: 11px;
            font-weight: bold;
            margin-bottom: 8px;
            color: #000;
        }}
        
        /* Edge Tooltip */
        #edge-tooltip {{
            position: absolute;
            opacity: 0;
            background-color: rgba(40, 40, 40, 0.95);
            border: 1px solid #ce9178;
            border-radius: 6px;
            padding: 10px;
            pointer-events: none;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
            max-width: 250px;
            z-index: 9;
            font-size: 12px;
            color: #d4d4d4;
        }}
        
        #edge-tooltip .relation {{
            color: #ce9178;
            font-weight: bold;
            margin-bottom: 4px;
            display: block;
        }}
    </style>
</head>
<body>

<div id="graph-container"></div>
<div id="tooltip"></div>
<div id="edge-tooltip"></div>

<script>
    const graphData = {{
        "nodes": {json.dumps(nodes)},
        "links": {json.dumps(formatted_edges)}
    }};

    const width = window.innerWidth;
    const height = window.innerHeight;

    // Color scale for categories
    const colorScale = d3.scaleOrdinal(d3.schemeSet3);
    
    // Assign basic colors based on category string hash
    function getColor(category) {{
        if(!category) return "#999";
        return colorScale(category);
    }}

    const svg = d3.select("#graph-container").append("svg")
        .attr("width", width)
        .attr("height", height)
        .call(d3.zoom().on("zoom", function (event) {{
            svg.attr("transform", event.transform)
        }}))
        .append("g");
        
    // Define arrow markers for directed edges
    svg.append("defs").append("marker")
        .attr("id", "arrowhead")
        .attr("viewBox", "-0 -5 10 10")
        .attr("refX", 25) // Offset from node center
        .attr("refY", 0)
        .attr("orient", "auto")
        .attr("markerWidth", 8)
        .attr("markerHeight", 8)
        .attr("xoverflow", "visible")
        .append("svg:path")
        .attr("d", "M 0,-5 L 10 ,0 L 0,5")
        .attr("fill", "#999")
        .style("stroke","none");

    const simulation = d3.forceSimulation(graphData.nodes)
        .force("link", d3.forceLink(graphData.links).id(d => d.id).distance(150))
        .force("charge", d3.forceManyBody().strength(-400))
        .force("center", d3.forceCenter(width / 2, height / 2))
        .force("collide", d3.forceCollide().radius(40));

    const link = svg.append("g")
        .attr("class", "links")
        .selectAll("line")
        .data(graphData.links)
        .enter().append("line")
        .attr("class", "link")
        .attr("marker-end", "url(#arrowhead)")
        .on("mouseover", showEdgeTooltip)
        .on("mouseout", hideEdgeTooltip);
        
    // Optional Edge Labels
    const linkText = svg.append("g")
        .selectAll("text")
        .data(graphData.links)
        .enter().append("text")
        .attr("class", "link-label")
        .attr("dy", -4)
        .attr("text-anchor", "middle")
        .text(d => d.relation);

    const node = svg.append("g")
        .attr("class", "nodes")
        .selectAll("g")
        .data(graphData.nodes)
        .enter().append("g")
        .attr("class", "node")
        .call(d3.drag()
            .on("start", dragstarted)
            .on("drag", dragged)
            .on("end", dragended))
        .on("mouseover", showTooltip)
        .on("mouseout", hideTooltip);

    node.append("circle")
        .attr("r", 15)
        .attr("fill", d => getColor(d.category));

    node.append("text")
        .attr("dx", 18)
        .attr("dy", ".35em")
        .text(d => d.label);

    simulation.on("tick", () => {{
        link
            .attr("x1", d => d.source.x)
            .attr("y1", d => d.source.y)
            .attr("x2", d => d.target.x)
            .attr("y2", d => d.target.y);

        node
            .attr("transform", d => `translate(${{d.x}},${{d.y}})`);
            
        linkText
            .attr("x", d => (d.source.x + d.target.x) / 2)
            .attr("y", d => (d.source.y + d.target.y) / 2)
            // Rotate label to align with edge
            .attr("transform", function(d) {{
                const x = (d.source.x + d.target.x) / 2;
                const y = (d.source.y + d.target.y) / 2;
                const angle = Math.atan2(d.target.y - d.source.y, d.target.x - d.source.x) * 180 / Math.PI;
                // Flip text if upside down
                let rot = angle;
                if(angle > 90 || angle < -90) {{
                    rot += 180;
                }}
                return `rotate(${{rot}}, ${{x}}, ${{y}})`;
            }});
    }});
    
    // Tooltip logic
    const tooltip = d3.select("#tooltip");
    const edgeTooltip = d3.select("#edge-tooltip");

    function showTooltip(event, d) {{
        d3.select(this).select("circle")
            .transition().duration(200)
            .attr("r", 20)
            .style("stroke", "#fff")
            .style("stroke-width", "3px");

        tooltip.transition().duration(200).style("opacity", 1);
        
        let html = `<h3>${{d.label}}</h3>`;
        if (d.category) {{
            html += `<span class="category-badge" style="background-color: ${{getColor(d.category)}}">${{d.category}}</span>`;
        }}
        if (d.description) {{
            html += `<div class="tooltip-row"><span class="tooltip-label">Description:</span> ${{d.description}}</div>`;
        }}
        if (d.explanation) {{
            html += `<div class="tooltip-row"><span class="tooltip-label">Context:</span> ${{d.explanation}}</div>`;
        }}

        tooltip.html(html)
            .style("left", (event.pageX + 15) + "px")
            .style("top", (event.pageY - 28) + "px");
    }}

    function hideTooltip(event, d) {{
        d3.select(this).select("circle")
            .transition().duration(200)
            .attr("r", 15)
            .style("stroke", "#333")
            .style("stroke-width", "1.5px");

        tooltip.transition().duration(500).style("opacity", 0);
    }}
    
    function showEdgeTooltip(event, d) {{
        d3.select(this)
            .transition().duration(200)
            .style("stroke", "#ce9178")
            .style("stroke-width", "3px");
            
        edgeTooltip.transition().duration(200).style("opacity", 1);
        
        edgeTooltip.html(`
            <span class="relation">${{d.source.label}} ➔ ${{d.target.label}}</span>
            <div style="margin-bottom:4px"><strong>Relation:</strong> ${{d.relation}}</div>
            <div><strong>Quote:</strong> <i>"${{d.context}}"</i></div>
        `)
            .style("left", (event.pageX + 15) + "px")
            .style("top", (event.pageY - 28) + "px");
    }}
    
    function hideEdgeTooltip(event, d) {{
        d3.select(this)
            .transition().duration(200)
            .style("stroke", "#555")
            .style("stroke-width", "1.5px");
            
        edgeTooltip.transition().duration(500).style("opacity", 0);
    }}

    // Drag functions
    function dragstarted(event, d) {{
        if (!event.active) simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
    }}

    function dragged(event, d) {{
        d.fx = event.x;
        d.fy = event.y;
    }}

    function dragended(event, d) {{
        if (!event.active) simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
    }}
</script>

</body>
</html>
"""

    os.makedirs(os.path.dirname(output_html), exist_ok=True)
    with open(output_html, 'w') as f:
        f.write(html_content)
        
    print(f"Graph visualization saved to {output_html}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate D3 Graph visualization")
    parser.add_argument('--input', type=str, default='data/raw_extraction.jsonl', help='Input JSONL file')
    parser.add_argument('--output', type=str, default='data/graph_visualization.html', help='Output HTML file')
    args = parser.parse_args()
    
    generate_html(args.input, args.output)
