# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 11:00:34 2026

@author: cartin
"""

import numpy as np

from copy import deepcopy
from trivalent import Graph

#-----------------------------------------------------------------------------#

def fourMove(G, edge_idx):
    """
        Perform the Bowen-Fisk 4-move on an edge.
    """
    
    vert_idx = int(G.edge_list[edge_idx, 0])
    
    _, move_perm = G.pachner13(vert_idx)
    edge_idx = abs(int(move_perm[edge_idx])) - 1
    new_edge, _ = G.pachner22(edge_idx)
    
    if new_edge < 0:
        raise RuntimeError("Unexpected failure of 4-move")

#-----------------------------------------------------------------------------#

# Initialization

numVert = 4
maxNumVert = 18

numEdges = 3 * numVert // 2

graphQueue = [Graph.create_tet()]

while numVert < maxNumVert:
    
    numEdges += 3
    
    # Go through each possible vertex number V, and build V + 2 graphs from
    # previous list of V graphs
    
    resultQueue = []
    
    graphEdgeList = []
    grpElem, grpPtr = [], [0]
    
    while len(graphQueue) > 0:
        nextGraph = graphQueue.pop()
        
        # Vertex-based moves
        
        for vert in range(numVert):
            H = deepcopy(nextGraph)
            H.pachner13(vert)
            
            if H not in resultQueue:
                resultQueue.append(H)
                
                graphEdgeList.append(H.edge_list)
                
                H_grp = H.find_sym()
                grpElem.extend(H_grp)
                grpPtr.append(len(H_grp) + grpPtr[-1])

        # Edge-based moves
        
        nonIsoEdges = nextGraph.find_noniso_edges()
        
        for edge in nonIsoEdges:
            H = deepcopy(nextGraph)
            fourMove(H, edge)
            
            if H not in resultQueue:
                resultQueue.append(H)
                
                graphEdgeList.append(H.edge_list)
                
                H_grp = H.find_sym()
                grpElem.extend(H_grp)
                grpPtr.append(len(H_grp) + grpPtr[-1])
                
    # Create Pachner graph from results using non-iso edges, record all move
    # results regardless of symmetry
    
    col, data, ptr = [], [], [0]
    srcEdgeIdx, srcEdgePtr, tgtGraphList, movePermList = [], [0], [], []
    
    for srcGraphNum, graph in enumerate(resultQueue):
        
        symGrp = np.asarray(grpElem[grpPtr[srcGraphNum] : grpPtr[srcGraphNum + 1]], \
                            dtype = np.int8)
        
        edgeSiteList = graph.find_noniso_edges(sym_grp = symGrp)
            
        cntr, nonIsoCntr = 0, 0
        
        for edgeIdx in range(numEdges):
            newGraph = deepcopy(graph)
            
            newEdge, movePerm = newGraph.pachner22(edgeIdx)
            
            if newEdge == -1:
                continue
            
            for graphNum, stdGraph in enumerate(resultQueue):
                
                isoPerm = newGraph.is_isomorphic(stdGraph)
                
                if isoPerm is not None:
                    totalPerm = (np.sign(movePerm) * isoPerm[np.abs(movePerm) - 1])
            
                    srcEdgeIdx.append(edgeIdx)
                    cntr += 1
                    tgtGraphList.append(graphNum)
                    movePermList.append(totalPerm)
                    
                    if edgeIdx in edgeSiteList:
                        col.append(graphNum)
                        data.append(1)
                        nonIsoCntr += 1
                    
                    break
                
            else:
                raise RuntimeError(f'Target graph not found for edge {edgeIdx}')
                
        ptr.append(nonIsoCntr + ptr[-1])
        srcEdgePtr.append(cntr + srcEdgePtr[-1])
        
    # Tests
    
    numGraphs = len(resultQueue)

    assert len(graphEdgeList) == numGraphs
    
    assert len(grpPtr) == numGraphs + 1
    assert len(ptr) == numGraphs + 1
    assert len(srcEdgePtr) == numGraphs + 1
    
    assert grpPtr[-1] == len(grpElem)
    assert ptr[-1] == len(col) == len(data)
    
    assert srcEdgePtr[-1] == len(srcEdgeIdx)
    assert len(srcEdgeIdx) == len(tgtGraphList) == len(movePermList)
    
    assert all(G.num_vert == numVert + 2 for G in resultQueue)
    assert all(G.num_edges == numEdges for G in resultQueue)
    assert all(G.num_faces == numEdges - G.num_vert + 2
               for G in resultQueue)
    
    assert max(grpPtr[-1], ptr[-1], srcEdgePtr[-1]) \
        <= np.iinfo(np.uint32).max
    
    # Save results to file

    numVert += 2
    
    np.savez_compressed(f'../data/V={numVert}-Pachner-graph-base.npz',

        edge_lists = np.asarray(graphEdgeList, dtype=np.uint8),
    
        grp_elem = np.asarray(grpElem, dtype = np.int8),
        grp_ptr = np.asarray(grpPtr, dtype = np.uint32),
    
        matrix_col = np.asarray(col, dtype = np.uint32),
        matrix_data = np.asarray(data, dtype = np.uint8),
        matrix_ptr = np.asarray(ptr, dtype = np.uint32),
    
        src_edge_idx = np.asarray(srcEdgeIdx, dtype = np.uint8),
        src_edge_ptr = np.asarray(srcEdgePtr, dtype = np.uint32),
        tgt_graphs = np.asarray(tgtGraphList, dtype = np.uint32),
        move_perm = np.asarray(movePermList, dtype = np.int8)
    )
    
    print(f'V = {numVert:2d}: num of graphs = {len(resultQueue):4d}')
    graphQueue = [graph for graph in resultQueue]