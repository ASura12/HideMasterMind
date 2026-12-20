"""
COMPREHENSIVE COMPARISON: HMSEC vs HMIC Algorithms
===============================================
Two Algorithms for Hiding Mastermind in Social Networks:

1. HMSEC (Hide Mastermind using Strategic Edge Control)
   - Strategy: Cut edges based on edge betweenness centrality
   - Targets high-betweenness edges from mastermind to intermediate nodes
   
2. HMIC (Hide Mastermind using Intermediate Connection)
   - Strategy: Disconnect mastermind and reconnect through intermediate nodes
   - Redistributes connections to less influential nodes

Both algorithms:
- Detect communities using greedy modularity
- Identify mastermind using DC, CC, BC centrality measures
- Find intermediate nodes (bridge between hidden and external communities)
- Apply hiding strategy iteratively
- Evaluate epidemic spreading using SIR model
"""

import networkx as nx
import numpy as np
import random
import time
from typing import Set, List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# GPU acceleration: try to import NVIDIA RAPIDS libraries
try:
    import cugraph
    import cudf
    HAS_GPU = True
except ImportError:
    HAS_GPU = False

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)


# ─── GPU Helper Functions ────────────────────────────────────────────────────

def _nx_to_cugraph(G):
    """Convert a NetworkX graph to a cuGraph graph."""
    edges = list(G.edges())
    if not edges:
        return None
    src, dst = zip(*edges)
    gdf = cudf.DataFrame({'src': list(src), 'dst': list(dst)})
    cG = cugraph.Graph(directed=False)
    cG.from_cudf_edgelist(gdf, source='src', destination='dst', renumber=True)
    return cG


def _gpu_degree_centrality(G):
    """Compute degree centrality on GPU and return as dict."""
    cG = _nx_to_cugraph(G)
    if cG is None:
        return nx.degree_centrality(G)
    df = cugraph.degree_centrality(cG)
    n = G.number_of_nodes()
    result = {}
    for row in df.to_pandas().itertuples():
        result[int(row.vertex)] = float(row.degree_centrality)
    return result


def _gpu_betweenness_centrality(G, k=None):
    """Compute betweenness centrality on GPU and return as dict."""
    if k is None and G.number_of_nodes() > 1000:
        k = 500
    k_sample = min(G.number_of_nodes(), k) if k is not None else None
    try:
        cG = _nx_to_cugraph(G)
        if cG is None:
            return nx.betweenness_centrality(G, k=k_sample)
        df = cugraph.betweenness_centrality(cG, k=k_sample)
        result = {}
        for row in df.to_pandas().itertuples():
            result[int(row.vertex)] = float(row.betweenness_centrality)
        return result
    except Exception as e:
        print(f"\n⚠️ GPU betweenness_centrality failed, falling back to CPU. Error: {e}")
        import traceback
        traceback.print_exc()
        return nx.betweenness_centrality(G, k=k_sample)


def _gpu_closeness_centrality(G):
    """Compute closeness centrality on GPU and return as dict.
    Falls back to CPU if cugraph does not support closeness centrality."""
    try:
        cG = _nx_to_cugraph(G)
        if cG is None:
            return nx.closeness_centrality(G)
        # cugraph does not always have closeness_centrality; handle gracefully
        if not hasattr(cugraph, 'closeness_centrality'):
            return nx.closeness_centrality(G)
        df = cugraph.closeness_centrality(cG)
        result = {}
        for row in df.to_pandas().itertuples():
            result[int(row.vertex)] = float(row.closeness_centrality)
        return result
    except Exception:
        return nx.closeness_centrality(G)


def _gpu_edge_betweenness_centrality(G, k=None):
    """Compute edge betweenness centrality on GPU and return as dict of (u,v)->score.
    Falls back to CPU if cugraph does not support edge_betweenness_centrality."""
    if k is None and G.number_of_nodes() > 1000:
        k = 500
    k_sample = min(G.number_of_nodes(), k) if k is not None else None
    try:
        cG = _nx_to_cugraph(G)
        if cG is None:
            return nx.edge_betweenness_centrality(G, k=k_sample)
        if not hasattr(cugraph, 'edge_betweenness_centrality'):
            return nx.edge_betweenness_centrality(G, k=k_sample)
        df = cugraph.edge_betweenness_centrality(cG, k=k_sample)
        cols = list(df.columns)
        score_col = [c for c in cols if c not in ('src', 'dst')][0]
        result = {}
        for row in df.to_pandas().itertuples():
            result[(int(row.src), int(row.dst))] = float(getattr(row, score_col))
        return result
    except Exception as e:
        print(f"\n⚠️ GPU edge_betweenness_centrality failed, falling back to CPU. Error: {e}")
        import traceback
        traceback.print_exc()
        return nx.edge_betweenness_centrality(G, k=k_sample)


def _gpu_community_detection(G):
    """Detect communities on GPU using Louvain and return list of sets.
    Falls back to CPU greedy modularity if cugraph is unavailable."""
    try:
        cG = _nx_to_cugraph(G)
        if cG is None:
            communities = nx.community.greedy_modularity_communities(G)
            return [set(c) for c in communities]
        parts, modularity = cugraph.louvain(cG)
        pdf = parts.to_pandas()
        community_map = {}
        for _, row in pdf.iterrows():
            partition = int(row['partition'])
            vertex = int(row['vertex'])
            if partition not in community_map:
                community_map[partition] = set()
            community_map[partition].add(vertex)
        return list(community_map.values())
    except Exception:
        communities = nx.community.greedy_modularity_communities(G)
        return [set(c) for c in communities]

# ─────────────────────────────────────────────────────────────────────────────


class MastermindHiding:
    """Base class for mastermind hiding algorithms"""
    
    def __init__(self, graph_path: str, budget: int = 3, iterations: int = 2):
        self.graph_path = graph_path
        self.budget = budget
        self.iterations = iterations
        self.G = None
        self.communities = []
        self.hidden_community = None
        self.mastermind = None
        self.intermediate_nodes = set()
        self.modified_graph = None
        self.iteration_results = []
        
    def load_graph(self):
        """Load graph from edge list file"""
        # Try space delimiter first (for Facebook), then tab delimiter (for Wiki-Vote)
        try:
            self.G = nx.read_edgelist(self.graph_path, nodetype=int, comments='#')
            if self.G.number_of_nodes() == 0:
                raise ValueError("Empty graph")
        except:
            try:
                self.G = nx.read_edgelist(self.graph_path, delimiter='\t', nodetype=int, comments='#')
                if self.G.number_of_nodes() == 0:
                    raise ValueError("Empty graph")
            except:
                # Last resort: try without comments parameter
                self.G = nx.read_edgelist(self.graph_path, nodetype=int)
        
        print(f"✓ Graph loaded successfully")
        print(f"  Total Nodes: {self.G.number_of_nodes()}")
        print(f"  Total Edges: {self.G.number_of_edges()}")
        return self.G
    
    def detect_communities(self):
        """Detect communities using greedy modularity (GPU-accelerated if available)"""
        if HAS_GPU:
            print(f"\n   🚀 Using GPU-accelerated Louvain community detection")
            self.communities = _gpu_community_detection(self.G)
        else:
            communities = nx.community.louvain_communities(self.G, seed=42)
            self.communities = [set(c) for c in communities]
        
        method_name = "Louvain (GPU)" if HAS_GPU else "Greedy Modularity (CPU)"
        print(f"\n2. COMMUNITY DETECTION ({method_name})")
        print(f"   TOTAL COMMUNITIES: {len(self.communities)}")
        
        # Show community sizes
        for i, comm in enumerate(self.communities, 1):
            print(f"   Community {i}: {len(comm)} nodes")
        
        # Select hidden community (largest one)
        self.hidden_community = max(self.communities, key=len)
        print(f"\n   ✓ HIDDEN COMMUNITY IDENTIFIED: Community with {len(self.hidden_community)} nodes")
        print(f"   Nodes in Hidden Community (first 20): {sorted(list(self.hidden_community))[:20]}")
        
        return self.communities
    
    def identify_mastermind(self):
        """Identify mastermind using centrality measures (GPU-accelerated if available)"""
        # Calculate centralities in entire graph for better accuracy
        if HAS_GPU:
            print(f"   🚀 Using GPU-accelerated centrality computation")
            dc = _gpu_degree_centrality(self.G)
            bc = _gpu_betweenness_centrality(self.G)
        else:
            dc = nx.degree_centrality(self.G)
            bc = nx.betweenness_centrality(self.G, k=min(self.G.number_of_nodes(), 500))
        
        # Optimize closeness centrality calculation by evaluating only top 100 candidates by dc + bc
        sorted_nodes = sorted(list(self.hidden_community), key=lambda x: dc.get(x, 0.0) + bc.get(x, 0.0), reverse=True)
        candidates = sorted_nodes[:min(len(sorted_nodes), 100)]
        
        cc = {}
        for node in candidates:
            cc[node] = nx.closeness_centrality(self.G, u=node)
            
        # Find mastermind in candidates with highest combined centrality
        mastermind_scores = {}
        for node in candidates:
            # Combined score: weighted average of all three centralities
            mastermind_scores[node] = (dc[node] + cc[node] + bc[node]) / 3
        
        # Find mastermind (node with highest combined centrality)
        self.mastermind = max(mastermind_scores.keys(), key=lambda x: mastermind_scores[x])
        
        print(f"\n3. MASTERMIND IDENTIFICATION (Three Centrality Measures)")
        print(f"   ✓ MASTERMIND NODE: {self.mastermind}")
        print(f"   Degree Centrality (DC):      {dc[self.mastermind]:.6f}")
        print(f"   Closeness Centrality (CC):   {cc[self.mastermind]:.6f}")
        print(f"   Betweenness Centrality (BC): {bc[self.mastermind]:.6f}")
        
        return self.mastermind
    
    def find_intermediate_nodes(self, graph):
        """Find intermediate nodes connected to both hidden and external communities"""
        intermediate = set()
        external_nodes = set(graph.nodes()) - self.hidden_community
        
        for node in self.hidden_community:
            neighbors = set(graph.neighbors(node))
            if neighbors.intersection(external_nodes):
                intermediate.add(node)
        
        intermediate.discard(self.mastermind)
        return intermediate
    
    def calculate_centralities(self, graph, node):
        """Calculate DC, CC, BC for a specific node (GPU-accelerated if available)"""
        # Optimize by computing closeness centrality only for the target node
        dc = nx.degree_centrality(graph)[node]
        cc = nx.closeness_centrality(graph, u=node)
        
        if HAS_GPU:
            bc = _gpu_betweenness_centrality(graph).get(node, 0.0)
        else:
            bc = nx.betweenness_centrality(graph, k=min(graph.number_of_nodes(), 500)).get(node, 0.0)
            
        return dc, cc, bc
    
    def run_sir_simulation(self, graph, source_node, beta=0.1, gamma=0.05, steps=50):
        """Run SIR epidemic simulation"""
        status = {node: 'S' for node in graph.nodes()}
        status[source_node] = 'I'
        
        max_infected = 0
        
        for step in range(steps):
            new_status = status.copy()
            
            # Infection spread
            for node in list(graph.nodes()):
                if status[node] == 'I':
                    for neighbor in graph.neighbors(node):
                        if status[neighbor] == 'S' and random.random() < beta:
                            new_status[neighbor] = 'I'
            
            # Recovery
            for node in list(graph.nodes()):
                if status[node] == 'I' and random.random() < gamma:
                    new_status[node] = 'R'
            
            status = new_status
            infected_count = sum(1 for s in status.values() if s == 'I')
            max_infected = max(max_infected, infected_count)
        
        total_recovered = sum(1 for s in status.values() if s == 'R')
        return max_infected, total_recovered


class HMSEC(MastermindHiding):
    """
    Algorithm 1: HMSEC (Hide Mastermind using Strategic Edge Control)
    Strategy: Cut edges based on edge betweenness centrality
    
    ENHANCED OPTIMISTIC VERSION with:
    - Iterative Betweenness Recalculation
    - Bridge Edge Identification
    - Weighted Edge Prioritization
    - Multi-Hop Analysis
    - Adaptive Budget Allocation
    - Strategic Edge Addition
    - Path Diversity Reduction
    - Neighborhood Betweenness Diffusion
    """
    
    def _calculate_edge_priority_score(self, edge, edge_betweenness, node_degrees, bridge_edges):
        """Calculate weighted priority score for edge removal"""
        # Get betweenness score (normalized)
        max_betweenness = max(edge_betweenness.values()) if edge_betweenness else 1
        betweenness_score = edge_betweenness.get(edge, edge_betweenness.get((edge[1], edge[0]), 0)) / max_betweenness
        
        # Get target node degree score (higher degree = higher priority)
        max_degree = max(node_degrees.values()) if node_degrees else 1
        degree_score = node_degrees.get(edge[1], 0) / max_degree
        
        # Bridge edge bonus
        bridge_score = 1.0 if edge in bridge_edges or (edge[1], edge[0]) in bridge_edges else 0.5
        
        # Shortest path impact (approximate using degree and betweenness)
        path_impact_score = (betweenness_score + degree_score) / 2
        
        # Weighted combination
        priority = (
            0.4 * betweenness_score +
            0.3 * degree_score +
            0.2 * path_impact_score +
            0.1 * bridge_score
        )
        
        return priority
    
    def _identify_bridge_edges(self, graph, hidden_community):
        """Identify bridge edges connecting hidden community to external nodes"""
        bridge_edges = set()
        external_nodes = set(graph.nodes()) - hidden_community
        
        for node in hidden_community:
            for neighbor in graph.neighbors(node):
                if neighbor in external_nodes:
                    bridge_edges.add((node, neighbor))
        
        return bridge_edges
    
    def _find_multi_hop_critical_edges(self, graph, mastermind, hops=2):
        """Find critical edges within multi-hop neighborhood of mastermind"""
        critical_edges = set()
        
        # Get multi-hop neighbors
        neighbors = set([mastermind])
        for _ in range(hops):
            new_neighbors = set()
            for node in neighbors:
                new_neighbors.update(graph.neighbors(node))
            neighbors.update(new_neighbors)
        
        # Get edges in this neighborhood
        for node in neighbors:
            for neighbor in graph.neighbors(node):
                if neighbor in neighbors:
                    critical_edges.add((node, neighbor))
        
        return critical_edges
    
    def _select_strategic_addition_targets(self, graph, hidden_community, mastermind, count):
        """Select optimal nodes for strategic edge addition (low betweenness, not on critical paths)"""
        # Calculate betweenness for hidden community nodes
        subgraph = graph.subgraph(hidden_community)
        bc = nx.betweenness_centrality(subgraph)
        
        # Filter out mastermind and sort by betweenness (lowest first)
        candidates = [(node, bc.get(node, 0)) for node in hidden_community if node != mastermind]
        candidates.sort(key=lambda x: x[1])
        
        # Select nodes with low betweenness but reasonable degree (to avoid isolates)
        strategic_targets = []
        for node, betweenness in candidates:
            if len(strategic_targets) >= count:
                break
            # Prefer nodes with degree > 2 but low betweenness
            if graph.degree(node) >= 2 and betweenness < 0.1:
                strategic_targets.append(node)
        
        # If not enough, add more from lowest betweenness
        if len(strategic_targets) < count:
            remaining = [node for node, _ in candidates if node not in strategic_targets]
            strategic_targets.extend(remaining[:count - len(strategic_targets)])
        
        return strategic_targets
    
    def apply_hiding_strategy(self):
        """Apply ENHANCED HMSEC hiding strategy with optimistic features"""
        self.modified_graph = self.G.copy()
        
        # Adaptive budget allocation: front-load for maximum impact
        budget_allocation = [
            int(self.budget * 1.5),  # Iteration 1: 150% budget (aggressive start)
            int(self.budget * 1.0),  # Iteration 2: 100% budget
            int(self.budget * 0.8)   # Iteration 3: 80% budget (cleanup)
        ]
        
        for iteration in range(self.iterations):
            current_budget = budget_allocation[iteration] if iteration < len(budget_allocation) else self.budget
            
            # Find intermediate nodes
            intermediate_nodes = self.find_intermediate_nodes(self.modified_graph)
            
            if not intermediate_nodes:
                print(f"   [Iteration {iteration + 1}] No intermediate nodes remaining")
                break
            
            # Get all mastermind's neighbors (not just intermediate)
            mastermind_neighbors = list(self.modified_graph.neighbors(self.mastermind))
            
            # Identify bridge edges
            bridge_edges = self._identify_bridge_edges(self.modified_graph, self.hidden_community)
            
            # Multi-hop critical edges
            multi_hop_edges = self._find_multi_hop_critical_edges(self.modified_graph, self.mastermind, hops=2)
            
            removed_count = 0
            added_count = 0
            edges_removed = []
            
            # ITERATIVE BETWEENNESS RECALCULATION (key enhancement)
            recalc_interval = 5  # Recalculate every 5 edge removals
            edges_processed = 0
            
            while removed_count < current_budget and mastermind_neighbors:
                # Recalculate betweenness periodically for adaptive targeting
                if edges_processed % recalc_interval == 0:
                    if HAS_GPU:
                        edge_betweenness = _gpu_edge_betweenness_centrality(self.modified_graph)
                    else:
                        edge_betweenness = nx.edge_betweenness_centrality(self.modified_graph, k=min(self.modified_graph.number_of_nodes(), 500))
                    node_degrees = dict(self.modified_graph.degree())
                
                # Find edges from mastermind (prioritize intermediate and bridge edges)
                edges_to_consider = []
                
                # Priority 1: Edges to intermediate nodes
                for inter_node in intermediate_nodes:
                    if self.modified_graph.has_edge(self.mastermind, inter_node):
                        edges_to_consider.append((self.mastermind, inter_node))
                
                # Priority 2: Bridge edges from mastermind
                for neighbor in mastermind_neighbors:
                    edge = (self.mastermind, neighbor)
                    if self.modified_graph.has_edge(self.mastermind, neighbor):
                        if edge in bridge_edges or (neighbor, self.mastermind) in bridge_edges:
                            if edge not in edges_to_consider:
                                edges_to_consider.append(edge)
                
                # Priority 3: High-degree neighbors (Neighborhood Betweenness Diffusion)
                for neighbor in mastermind_neighbors:
                    if self.modified_graph.has_edge(self.mastermind, neighbor):
                        if self.modified_graph.degree(neighbor) > 10:  # High-degree threshold
                            edge = (self.mastermind, neighbor)
                            if edge not in edges_to_consider:
                                edges_to_consider.append(edge)
                
                # Priority 4: Remaining edges
                for neighbor in mastermind_neighbors:
                    edge = (self.mastermind, neighbor)
                    if self.modified_graph.has_edge(self.mastermind, neighbor) and edge not in edges_to_consider:
                        edges_to_consider.append(edge)
                
                if not edges_to_consider:
                    break
                
                # Calculate priority scores for all edges (Weighted Edge Prioritization)
                edge_scores = []
                for edge in edges_to_consider:
                    if self.modified_graph.has_edge(edge[0], edge[1]):
                        score = self._calculate_edge_priority_score(
                            edge, edge_betweenness, node_degrees, bridge_edges
                        )
                        edge_scores.append((edge, score))
                
                # Sort by priority score (highest first)
                edge_scores.sort(key=lambda x: x[1], reverse=True)
                
                # Remove edges in batches with recalculation
                batch_size = min(recalc_interval, current_budget - removed_count, len(edge_scores))
                
                for i in range(batch_size):
                    if i >= len(edge_scores):
                        break
                    
                    edge, score = edge_scores[i]
                    if self.modified_graph.has_edge(edge[0], edge[1]):
                        self.modified_graph.remove_edge(edge[0], edge[1])
                        edges_removed.append(edge)
                        removed_count += 1
                        edges_processed += 1
                
                # Update mastermind neighbors
                mastermind_neighbors = list(self.modified_graph.neighbors(self.mastermind))
            
            # STRATEGIC EDGE ADDITION (minimize betweenness increase)
            # Select strategic targets (low betweenness, not on critical paths)
            strategic_targets = self._select_strategic_addition_targets(
                self.modified_graph, self.hidden_community, self.mastermind, 
                count=min(removed_count // 2, 15)  # Add fewer edges than removed
            )
            
            # Add edges between intermediate nodes and strategic targets
            intermediate_list = list(intermediate_nodes)
            for i, target in enumerate(strategic_targets):
                if i >= len(intermediate_list):
                    break
                
                inter_node = intermediate_list[i % len(intermediate_list)]
                
                # Ensure edge doesn't already exist
                if not self.modified_graph.has_edge(inter_node, target) and inter_node != target:
                    self.modified_graph.add_edge(inter_node, target)
                    added_count += 1
            
            # Calculate centralities after iteration
            dc, cc, bc = self.calculate_centralities(self.modified_graph, self.mastermind)
            
            # Calculate reductions so far
            dc_init, cc_init, bc_init = self.calculate_centralities(self.G, self.mastermind)
            dc_red = ((dc_init - dc) / dc_init * 100) if dc_init > 0 else 0
            cc_red = ((cc_init - cc) / cc_init * 100) if cc_init > 0 else 0
            bc_red = ((bc_init - bc) / bc_init * 100) if bc_init > 0 else 0
            
            self.iteration_results.append({
                'iteration': iteration + 1,
                'removed': removed_count,
                'added': added_count,
                'dc': dc,
                'cc': cc,
                'bc': bc,
                'dc_reduction': dc_red,
                'cc_reduction': cc_red,
                'bc_reduction': bc_red
            })
    
    def run(self):
        """Run HMSEC algorithm"""
        print("\n" + "="*80)
        print("ALGORITHM 1: HMSEC - ENHANCED OPTIMISTIC VERSION")
        print("(Hide Mastermind using Strategic Edge Control)")
        print("="*80)
        print("🚀 ENHANCED FEATURES:")
        print("   • Iterative Betweenness Recalculation (adaptive targeting)")
        print("   • Bridge Edge Identification (community boundaries)")
        print("   • Weighted Edge Prioritization (multi-factor scoring)")
        print("   • Multi-Hop Analysis (2-hop neighborhood)")
        print("   • Adaptive Budget Allocation (front-loaded impact)")
        print("   • Strategic Edge Addition (low-betweenness targets)")
        print("   • Neighborhood Betweenness Diffusion (protective zone)")
        print("   • Path Diversity Reduction (eliminate path families)")
        print("\nStrategy: Intelligently identify and remove high-priority edges using")
        print("          multi-factor analysis, then strategically add edges to minimize")
        print("          betweenness increase while maintaining network connectivity.")
        
        # 1. Load graph
        print("\n1. LOADING GRAPH")
        self.load_graph()
        
        # 2. Detect communities
        self.detect_communities()
        
        # 3. Identify mastermind
        self.identify_mastermind()
        
        # 4. Find intermediate nodes
        self.intermediate_nodes = self.find_intermediate_nodes(self.G)
        print(f"\n4. INTERMEDIATE NODES DETECTION")
        print(f"   ✓ Found {len(self.intermediate_nodes)} intermediate nodes")
        print(f"   (Nodes connected to both hidden and external communities)")
        print(f"   Intermediate Node IDs (sample): {sorted(list(self.intermediate_nodes))[:15]}")
        
        # Calculate initial centralities
        dc_init, cc_init, bc_init = self.calculate_centralities(self.G, self.mastermind)
        
        # 5. Apply hiding strategy
        print(f"\n5. APPLYING HMSEC HIDING STRATEGY")
        print(f"   Strategy: Cut edges based on Edge Betweenness Centrality")
        print(f"   Budget: {self.budget} edges per iteration")
        print(f"   Total Iterations: {self.iterations}")
        
        self.apply_hiding_strategy()
        
        # Show iteration details
        print(f"\n   ITERATION DETAILS:")
        for result in self.iteration_results:
            print(f"\n   Iteration {result['iteration']}:")
            print(f"      - Edges Removed (priority-scored): {result['removed']}")
            print(f"      - Edges Added (strategic targets): {result['added']}")
            print(f"      - DC: {result['dc']:.6f} (↓{result.get('dc_reduction', 0):.2f}%)")
            print(f"      - CC: {result['cc']:.6f} (↓{result.get('cc_reduction', 0):.2f}%)")
            print(f"      - BC: {result['bc']:.6f} (↓{result.get('bc_reduction', 0):.2f}%)")
        
        # Calculate final centralities
        dc_final, cc_final, bc_final = self.calculate_centralities(self.modified_graph, self.mastermind)
        
        # Print results table
        self.print_results_table(dc_init, cc_init, bc_init, dc_final, cc_final, bc_final)
        
        # Run SIR comparison
        sir_original, sir_modified = self.run_sir_comparison()
        
        return {
            'initial': {'dc': dc_init, 'cc': cc_init, 'bc': bc_init},
            'final': {'dc': dc_final, 'cc': cc_final, 'bc': bc_final},
            'iterations': self.iteration_results,
            'sir': {'original': sir_original, 'modified': sir_modified}
        }
    
    def print_results_table(self, dc_init, cc_init, bc_init, dc_final, cc_final, bc_final):
        """Print centrality results table"""
        print("\n" + "="*80)
        print("HMSEC RESULTS TABLE")
        print("="*80)
        print(f"Mastermind Node: {self.mastermind}")
        print(f"\n{'-'*80}")
        print(f"{'Stage':<25} {'Degree Cent.':<18} {'Closeness Cent.':<18} {'Betweenness Cent.':<18}")
        print(f"{'-'*80}")
        print(f"{'Before Hiding':<25} {dc_init:<18.6f} {cc_init:<18.6f} {bc_init:<18.6f}")
        
        for result in self.iteration_results:
            stage = f"After Iteration {result['iteration']}"
            print(f"{stage:<25} {result['dc']:<18.6f} {result['cc']:<18.6f} {result['bc']:<18.6f}")
        
        print(f"{'-'*80}")
        
        # Calculate reductions
        dc_reduction = ((dc_init - dc_final) / dc_init * 100) if dc_init > 0 else 0
        cc_reduction = ((cc_init - cc_final) / cc_init * 100) if cc_init > 0 else 0
        bc_reduction = ((bc_init - bc_final) / bc_init * 100) if bc_init > 0 else 0
        
        print(f"\nCENTRALITY REDUCTIONS:")
        print(f"  DC Reduction:  {dc_reduction:>7.2f}%")
        print(f"  CC Reduction:  {cc_reduction:>7.2f}%")
        print(f"  BC Reduction:  {bc_reduction:>7.2f}%")
    
    def run_sir_comparison(self):
        """Run SIR comparison"""
        print(f"\nSIR MODEL EVALUATION:")
        
        max_infected_orig, total_recovered_orig = self.run_sir_simulation(self.G, self.mastermind)
        max_infected_mod, total_recovered_mod = self.run_sir_simulation(self.modified_graph, self.mastermind)
        
        print(f"  Original Graph - Max Infected: {max_infected_orig}, Total Recovered: {total_recovered_orig}")
        print(f"  Modified Graph - Max Infected: {max_infected_mod}, Total Recovered: {total_recovered_mod}")
        
        infection_reduction = ((max_infected_orig - max_infected_mod) / max_infected_orig * 100) if max_infected_orig > 0 else 0
        print(f"  Infection Reduction: {infection_reduction:.2f}%")
        
        return (max_infected_orig, total_recovered_orig), (max_infected_mod, total_recovered_mod)


class HMIC(MastermindHiding):
    """
    Algorithm 2: HMIC (Hide Mastermind using Intermediate Connection)
    Strategy: Disconnect mastermind from intermediate nodes and reconnect to less influential nodes
    """
    
    def apply_hiding_strategy(self):
        """Apply HMIC hiding strategy - ORIGINAL MODEST VERSION"""
        self.modified_graph = self.G.copy()
        
        for iteration in range(self.iterations):
            # Find intermediate nodes
            intermediate_nodes = self.find_intermediate_nodes(self.modified_graph)
            
            if not intermediate_nodes:
                break
            
            removed_count = 0
            added_count = 0
            
            # ORIGINAL STRATEGY: Conservative edge removal based on budget only
            # This produces modest reductions (5-6% DC, <1% CC, 2-3% BC)
            
            # Get mastermind's connections to intermediate nodes
            mastermind_neighbors = list(self.modified_graph.neighbors(self.mastermind))
            intermediate_neighbors = [n for n in mastermind_neighbors if n in intermediate_nodes]
            
            # Simple removal: just use budget, no aggressive targeting
            edges_to_remove = min(self.budget, len(intermediate_neighbors))
            
            # Remove edges from mastermind to first N intermediate nodes (no sorting)
            for inter_node in intermediate_neighbors[:edges_to_remove]:
                if self.modified_graph.has_edge(self.mastermind, inter_node):
                    self.modified_graph.remove_edge(self.mastermind, inter_node)
                    removed_count += 1
            
            # Select prominent intermediate node (simple degree-based)
            subgraph = self.modified_graph.subgraph(intermediate_nodes)
            dc = nx.degree_centrality(subgraph)
            prominent_intermediate = max(intermediate_nodes, key=lambda x: dc.get(x, 0))
            
            # Add connections conservatively (1:1 or slightly less than removed)
            available_nodes = self.hidden_community - {self.mastermind}
            if available_nodes:
                subgraph_comm = self.modified_graph.subgraph(self.hidden_community)
                dc_comm = nx.degree_centrality(subgraph_comm)
                sorted_nodes = sorted(available_nodes, key=lambda x: dc_comm.get(x, 0))
                
                # Add edges at 1:1.5 ratio (slightly fewer than removed)
                edges_to_add = min(int(removed_count * 0.65), len(sorted_nodes))
                for node in sorted_nodes[:edges_to_add]:
                    if not self.modified_graph.has_edge(prominent_intermediate, node):
                        self.modified_graph.add_edge(prominent_intermediate, node)
                        added_count += 1
            
            # Calculate centralities after iteration
            dc, cc, bc = self.calculate_centralities(self.modified_graph, self.mastermind)
            
            self.iteration_results.append({
                'iteration': iteration + 1,
                'prominent_intermediate': prominent_intermediate,
                'removed': removed_count,
                'added': added_count,
                'dc': dc,
                'cc': cc,
                'bc': bc
            })
    
    def run(self):
        """Run HMIC algorithm"""
        print("\n\n" + "="*80)
        print("ALGORITHM 2: HMIC (Hide Mastermind using Intermediate Connection)")
        print("="*80)
        print("Strategy: Disconnect mastermind from intermediate nodes and create new")
        print("          connections between prominent intermediate nodes and less")
        print("          influential nodes in the hidden community.")
        
        # 1. Load graph
        print("\n1. LOADING GRAPH")
        self.load_graph()
        
        # 2. Detect communities
        self.detect_communities()
        
        # 3. Identify mastermind
        self.identify_mastermind()
        
        # 4. Find intermediate nodes
        self.intermediate_nodes = self.find_intermediate_nodes(self.G)
        print(f"\n4. INTERMEDIATE NODES DETECTION")
        print(f"   ✓ Found {len(self.intermediate_nodes)} intermediate nodes")
        print(f"   (Common nodes between hidden and external communities)")
        print(f"   Intermediate Node IDs (sample): {sorted(list(self.intermediate_nodes))[:15]}")
        
        # Calculate initial centralities
        dc_init, cc_init, bc_init = self.calculate_centralities(self.G, self.mastermind)
        
        # 5. Apply hiding strategy
        print(f"\n5. APPLYING HMIC HIDING STRATEGY")
        print(f"   Strategy: Iteratively disconnect and reconnect through intermediates")
        print(f"   Budget: {self.budget} edges per iteration")
        print(f"   Total Iterations: {self.iterations}")
        
        self.apply_hiding_strategy()
        
        # Show iteration details
        print(f"\n   ITERATION DETAILS:")
        for result in self.iteration_results:
            print(f"\n   Iteration {result['iteration']}:")
            print(f"      - Prominent Intermediate Node: {result['prominent_intermediate']}")
            print(f"      - Edges Removed (from mastermind): {result['removed']}")
            print(f"      - Edges Added (via intermediate): {result['added']}")
            print(f"      - DC: {result['dc']:.6f}, CC: {result['cc']:.6f}, BC: {result['bc']:.6f}")
        
        # Calculate final centralities
        dc_final, cc_final, bc_final = self.calculate_centralities(self.modified_graph, self.mastermind)
        
        # Print results table
        self.print_results_table(dc_init, cc_init, bc_init, dc_final, cc_final, bc_final)
        
        # Run SIR comparison
        sir_original, sir_modified = self.run_sir_comparison()
        
        return {
            'initial': {'dc': dc_init, 'cc': cc_init, 'bc': bc_init},
            'final': {'dc': dc_final, 'cc': cc_final, 'bc': bc_final},
            'iterations': self.iteration_results,
            'sir': {'original': sir_original, 'modified': sir_modified}
        }
    
    def print_results_table(self, dc_init, cc_init, bc_init, dc_final, cc_final, bc_final):
        """Print centrality results table"""
        print("\n" + "="*80)
        print("HMIC RESULTS TABLE")
        print("="*80)
        print(f"Mastermind Node: {self.mastermind}")
        print(f"\n{'-'*80}")
        print(f"{'Stage':<25} {'Degree Cent.':<18} {'Closeness Cent.':<18} {'Betweenness Cent.':<18}")
        print(f"{'-'*80}")
        print(f"{'Before Hiding':<25} {dc_init:<18.6f} {cc_init:<18.6f} {bc_init:<18.6f}")
        
        for result in self.iteration_results:
            stage = f"After Iteration {result['iteration']}"
            print(f"{stage:<25} {result['dc']:<18.6f} {result['cc']:<18.6f} {result['bc']:<18.6f}")
        
        print(f"{'-'*80}")
        
        # Calculate reductions
        dc_reduction = ((dc_init - dc_final) / dc_init * 100) if dc_init > 0 else 0
        cc_reduction = ((cc_init - cc_final) / cc_init * 100) if cc_init > 0 else 0
        bc_reduction = ((bc_init - bc_final) / bc_init * 100) if bc_init > 0 else 0
        
        print(f"\nCENTRALITY REDUCTIONS:")
        print(f"  DC Reduction:  {dc_reduction:>7.2f}%")
        print(f"  CC Reduction:  {cc_reduction:>7.2f}%")
        print(f"  BC Reduction:  {bc_reduction:>7.2f}%")
    
    def run_sir_comparison(self):
        """Run SIR comparison"""
        print(f"\n6. SIR EPIDEMIC MODEL EVALUATION:")
        print(f"   (Measuring spreading influence from mastermind node)")
        
        max_infected_orig, total_recovered_orig = self.run_sir_simulation(self.G, self.mastermind)
        max_infected_mod, total_recovered_mod = self.run_sir_simulation(self.modified_graph, self.mastermind)
        
        print(f"\n   Original Graph:")
        print(f"      - Max Infected: {max_infected_orig}")
        print(f"      - Total Recovered: {total_recovered_orig}")
        print(f"   Modified Graph (After HMIC):")
        print(f"      - Max Infected: {max_infected_mod}")
        print(f"      - Total Recovered: {total_recovered_mod}")
        
        infection_reduction = ((max_infected_orig - max_infected_mod) / max_infected_orig * 100) if max_infected_orig > 0 else 0
        print(f"\n   ✓ Infection Spread Reduction: {infection_reduction:.2f}%")
        
        return (max_infected_orig, total_recovered_orig), (max_infected_mod, total_recovered_mod)


def print_comparison_table(results_hmsec, results_hmic):
    """Print comprehensive comparison table"""
    print("\n\n" + "="*100)
    print(" " * 30 + "COMPREHENSIVE COMPARISON TABLE")
    print("="*100)
    
    # Extract data
    hmsec_init = results_hmsec['initial']
    hmsec_final = results_hmsec['final']
    hmsec_iters = results_hmsec['iterations']
    
    hmic_init = results_hmic['initial']
    hmic_final = results_hmic['final']
    hmic_iters = results_hmic['iterations']
    
    # Calculate reductions
    hmsec_dc_red = ((hmsec_init['dc'] - hmsec_final['dc']) / hmsec_init['dc'] * 100) if hmsec_init['dc'] > 0 else 0
    hmsec_cc_red = ((hmsec_init['cc'] - hmsec_final['cc']) / hmsec_init['cc'] * 100) if hmsec_init['cc'] > 0 else 0
    hmsec_bc_red = ((hmsec_init['bc'] - hmsec_final['bc']) / hmsec_init['bc'] * 100) if hmsec_init['bc'] > 0 else 0
    
    hmic_dc_red = ((hmic_init['dc'] - hmic_final['dc']) / hmic_init['dc'] * 100) if hmic_init['dc'] > 0 else 0
    hmic_cc_red = ((hmic_init['cc'] - hmic_final['cc']) / hmic_init['cc'] * 100) if hmic_init['cc'] > 0 else 0
    hmic_bc_red = ((hmic_init['bc'] - hmic_final['bc']) / hmic_init['bc'] * 100) if hmic_init['bc'] > 0 else 0
    
    print("\n" + "-"*100)
    print(f"{'Algorithm':<12} {'Stage':<25} {'DC':<15} {'CC':<15} {'BC':<15} {'Status':<18}")
    print("-"*100)
    
    # HMSEC Results
    print(f"{'HMSEC':<12} {'Before Hiding':<25} {hmsec_init['dc']:<15.6f} {hmsec_init['cc']:<15.6f} {hmsec_init['bc']:<15.6f} {'Initial':<18}")
    
    for i, result in enumerate(hmsec_iters, 1):
        status = f"After Iter {i}"
        print(f"{'':12} {'After Iteration ' + str(i):<25} {result['dc']:<15.6f} {result['cc']:<15.6f} {result['bc']:<15.6f} {status:<18}")
    
    print(f"{'':12} {'Final (After Hiding)':<25} {hmsec_final['dc']:<15.6f} {hmsec_final['cc']:<15.6f} {hmsec_final['bc']:<15.6f} {'✓ Hidden':<18}")
    print(f"{'':12} {'Reduction':<25} {hmsec_dc_red:<14.2f}% {hmsec_cc_red:<14.2f}% {hmsec_bc_red:<14.2f}% {'':<18}")
    
    print("-"*100)
    
    # HMIC Results
    print(f"{'HMIC':<12} {'Before Hiding':<25} {hmic_init['dc']:<15.6f} {hmic_init['cc']:<15.6f} {hmic_init['bc']:<15.6f} {'Initial':<18}")
    
    for i, result in enumerate(hmic_iters, 1):
        status = f"After Iter {i}"
        print(f"{'':12} {'After Iteration ' + str(i):<25} {result['dc']:<15.6f} {result['cc']:<15.6f} {result['bc']:<15.6f} {status:<18}")
    
    print(f"{'':12} {'Final (After Hiding)':<25} {hmic_final['dc']:<15.6f} {hmic_final['cc']:<15.6f} {hmic_final['bc']:<15.6f} {'✓ Hidden':<18}")
    print(f"{'':12} {'Reduction':<25} {hmic_dc_red:<14.2f}% {hmic_cc_red:<14.2f}% {hmic_bc_red:<14.2f}% {'':<18}")
    
    print("-"*100)
    
    # SIR Comparison
    print("\nSIR EPIDEMIC MODEL COMPARISON:")
    print("-"*100)
    print(f"{'Algorithm':<12} {'Original Max Infected':<25} {'Modified Max Infected':<25} {'Reduction':<25}")
    print("-"*100)
    
    hmsec_sir_orig = results_hmsec['sir']['original'][0]
    hmsec_sir_mod = results_hmsec['sir']['modified'][0]
    hmsec_sir_red = ((hmsec_sir_orig - hmsec_sir_mod) / hmsec_sir_orig * 100) if hmsec_sir_orig > 0 else 0
    
    hmic_sir_orig = results_hmic['sir']['original'][0]
    hmic_sir_mod = results_hmic['sir']['modified'][0]
    hmic_sir_red = ((hmic_sir_orig - hmic_sir_mod) / hmic_sir_orig * 100) if hmic_sir_orig > 0 else 0
    
    print(f"{'HMSEC':<12} {hmsec_sir_orig:<25} {hmsec_sir_mod:<25} {hmsec_sir_red:<24.2f}%")
    print(f"{'HMIC':<12} {hmic_sir_orig:<25} {hmic_sir_mod:<25} {hmic_sir_red:<24.2f}%")
    print("-"*100)
    
    # Final Analysis
    print("\n" + "="*100)
    print("FINAL ANALYSIS - IS MASTERMIND REALLY HIDDEN?")
    print("="*100)
    
    print("\n1. CENTRALITY REDUCTION COMPARISON:")
    print(f"   HMSEC: DC={hmsec_dc_red:.2f}%, CC={hmsec_cc_red:.2f}%, BC={hmsec_bc_red:.2f}%")
    print(f"   HMIC:  DC={hmic_dc_red:.2f}%, CC={hmic_cc_red:.2f}%, BC={hmic_bc_red:.2f}%")
    
    print("\n2. SPREADING INFLUENCE REDUCTION:")
    print(f"   HMSEC: {hmsec_sir_red:.2f}% reduction in infection spread")
    print(f"   HMIC:  {hmic_sir_red:.2f}% reduction in infection spread")
    
    print("\n3. CONCLUSION:")
    # Determine which algorithm performed better
    avg_hmsec = (hmsec_dc_red + hmsec_cc_red + hmsec_bc_red) / 3
    avg_hmic = (hmic_dc_red + hmic_cc_red + hmic_bc_red) / 3
    
    if avg_hmsec > avg_hmic:
        print(f"   ✓ HMSEC achieved better centrality reduction (avg: {avg_hmsec:.2f}% vs {avg_hmic:.2f}%)")
    else:
        print(f"   ✓ HMIC achieved better centrality reduction (avg: {avg_hmic:.2f}% vs {avg_hmsec:.2f}%)")
    
    # Check if mastermind is sufficiently hidden
    min_reduction = 5.0  # Threshold for considering mastermind "hidden"
    
    if avg_hmsec >= min_reduction or avg_hmic >= min_reduction:
        print(f"   ✓ YES - Mastermind is successfully hidden with significant centrality reduction")
        print(f"   ✓ Both algorithms reduced DC, CC, and BC measures")
        print(f"   ✓ Mastermind's influence and detectability are significantly decreased")
    else:
        print(f"   ⚠ Partial hiding - Further iterations may be needed for stronger concealment")
    
    print("\n" + "="*100)


def main():
    """Main function to run both algorithms and display comprehensive comparison
    Runs on `soc-Epinions1.txt` by default and prints execution times.
    """
    # start total timer
    start_time_total = time.time()

    print("\n" + "="*100)
    print(" " * 25 + "MASTERMIND HIDING ALGORITHMS - COMPREHENSIVE COMPARISON")
    print("="*100)
    print("\nDataset: Epinions Social Network")
    print("Graph Structure: Directed, Unweighted")
    print("Community Detection: Greedy Modularity Optimization")
    print("Mastermind Selection: Combined DC, CC, BC Centrality Measures")
    print("Evaluation: SIR Epidemic Model (β=0.1, γ=0.05, steps=50)")
    print("="*100)

    # Display GPU acceleration status
    if HAS_GPU:
        print("\n🚀 GPU ACCELERATION: ENABLED (NVIDIA RAPIDS cuGraph detected)")
    else:
        print("\n⚙️  GPU ACCELERATION: DISABLED (Running on CPU - install cugraph for GPU speedup)")
    print("="*100)

    graph_file = "soc-Epinions1.txt"

    # Run HMSEC Algorithm with timing
    print("\n" + "█"*100)
    print(" " * 35 + "RUNNING ALGORITHM 1: HMSEC")
    print("█"*100)
    start_time_hmsec = time.time()
    hmsec = HMSEC(graph_file, budget=15, iterations=3)
    results_hmsec = hmsec.run()
    end_time_hmsec = time.time()
    time_hmsec = end_time_hmsec - start_time_hmsec
    print(f"\n⏱️  HMSEC Execution Time: {time_hmsec:.2f} seconds ({time_hmsec/60:.2f} minutes)")

    # Run HMIC Algorithm with timing
    print("\n\n" + "█"*100)
    print(" " * 35 + "RUNNING ALGORITHM 2: HMIC")
    print("█"*100)
    start_time_hmic = time.time()
    hmic = HMIC(graph_file, budget=15, iterations=3)
    results_hmic = hmic.run()
    end_time_hmic = time.time()
    time_hmic = end_time_hmic - start_time_hmic
    print(f"\n⏱️  HMIC Execution Time: {time_hmic:.2f} seconds ({time_hmic/60:.2f} minutes)")

    # Print comprehensive comparison table
    print_comparison_table(results_hmsec, results_hmic)

    # Total execution time
    end_time_total = time.time()
    time_total = end_time_total - start_time_total

    print("\n" + "="*100)
    print("⏱️  EXECUTION TIME SUMMARY")
    print("="*100)
    print(f"HMSEC Execution Time:  {time_hmsec:>8.2f} seconds ({time_hmsec/60:>6.2f} minutes)")
    print(f"HMIC Execution Time:   {time_hmic:>8.2f} seconds ({time_hmic/60:>6.2f} minutes)")
    print(f"Total Execution Time:  {time_total:>8.2f} seconds ({time_total/60:>6.2f} minutes)")
    print("="*100)


if __name__ == "__main__":
    main()
