# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 08:45:31 2026

@author: cartin
"""

import numpy as np

from collections import deque
from trivalent import Graph, decode_parity_state, encode_parity_state, \
    find_min_parity_state, permute_parity_state
    
from scipy.sparse import coo_matrix
from trivalent import permute_parity_bits

from itertools import combinations
from functools import reduce
from operator import xor

#-----------------------------------------------------------------------------#

def compose_signed_perm(perm_A, perm_B):
    """
        With 1-based signed permutations, finds total permutation, assuming
        they are applied in the order (perm_B o perm_A)(x) = perm_B(perm_A(x)).
    """
    
    num_elem = len(perm_A)
    final_perm = np.zeros(num_elem, dtype = np.int8)
    
    for idx in range(num_elem):
        aaa = abs(perm_A[idx]) - 1
        aaa_sign = 1 if perm_A[idx] > 0 else -1
        
        bbb = abs(perm_B[aaa]) - 1
        bbb_sign = 1 if perm_B[aaa] > 0 else -1
        
        final_perm[idx] = aaa_sign * bbb_sign * (bbb + 1)
        
    return final_perm 
   
#-----------------------------------------------------------------------------#

def checkParity(parityBits, masks):
    """
        Check the even-parity condition at every vertex.
    """

    parityBits = int(parityBits)

    return all(
        (parityBits & mask).bit_count() % 2 == 0
        for mask in masks
    )
   
#-----------------------------------------------------------------------------#

# Initialization

numVert = 16
numEdges = 3 * numVert // 2

edgeMask = (1 << numEdges) - 1

# Import base matrix information for |V| value

data = np.load(f'../data/V={numVert}-Pachner-graph-base.npz')

graphList = data['edge_lists']
numGraph = len(graphList)

grpElem = data['grp_elem']
grpPtr = data['grp_ptr']

srcEdgeList = data['src_edge_idx']
srcEdgePtr = data['src_edge_ptr']
tgtGraphList = data['tgt_graphs']
movePermList = data['move_perm']

# Tests

assert len(grpPtr) == numGraph + 1
assert grpPtr[0] == 0
assert grpPtr[-1] == len(grpElem)
assert np.all(grpPtr[1:] > grpPtr[:-1])

assert len(srcEdgePtr) == numGraph + 1
assert srcEdgePtr[0] == 0
assert srcEdgePtr[-1] == len(srcEdgeList)
assert np.all(srcEdgePtr[1:] >= srcEdgePtr[:-1])

assert len(srcEdgeList) == len(tgtGraphList) == len(movePermList)
assert np.all(tgtGraphList < numGraph)
assert np.all(srcEdgeList < numEdges)

# Check that every stored permutation is valid

edgeLabels = np.arange(1, numEdges + 1)

for permArray in (grpElem, movePermList):

    assert permArray.ndim == 2
    assert permArray.shape[1] == numEdges

    assert np.all(
        np.sort(np.abs(permArray), axis=1) == edgeLabels
    )

#-----------------------------------------------------------------------------#

pachnerDict = {}

# Check capacity of encoded states

assert numVert >= 6 and numVert % 2 == 0
assert 0 < numEdges <= 64
assert numGraph <= (1 << (64 - numEdges))

# Read in information about all possible 2-2 moves

for graphNum in range(numGraph):
    pachnerDict[graphNum] = {}
    
    for iii in range(srcEdgePtr[graphNum], srcEdgePtr[graphNum + 1]):
        tgtGraphEdgeList = graphList[tgtGraphList[iii]]
        
        moveEdgeIdx = int(abs(movePermList[iii][srcEdgeList[iii]]) - 1)
        
        start, end = tgtGraphEdgeList[moveEdgeIdx]
        startEdgeInfo, endEdgeInfo = [], []
        
        # Read through final graph edges
        
        for edgeLabel, (u, v) in enumerate(tgtGraphEdgeList):
            if edgeLabel == moveEdgeIdx:
                continue
            
            if u == start:
                startEdgeInfo.append(edgeLabel)
            elif v == start:
                startEdgeInfo.append(edgeLabel)
                
            if u == end:
                endEdgeInfo.append(edgeLabel)
            elif v == end:
                endEdgeInfo.append(edgeLabel)
                
        assert len(startEdgeInfo) == 2
        assert len(endEdgeInfo) == 2

        # Put needed information into dict labeled with graph id, init edge idx
    
        pachnerDict[graphNum][srcEdgeList[iii]] = {
            'new_graph_num'   : int(tgtGraphList[iii]),
            'move_perm'       : movePermList[iii],
            'move_edge_idx'   : moveEdgeIdx,
            'start_edge_info' : startEdgeInfo,
            'end_edge_info'   : endEdgeInfo
            }

#-----------------------------------------------------------------------------#

# Construct vertex incidence bitmasks for each base graph

vertexMasks = []

for edgeList in graphList:

    masks = [0] * numVert

    for edgeIdx, (u, v) in enumerate(edgeList):
        masks[u] |= 1 << edgeIdx
        masks[v] |= 1 << edgeIdx

    vertexMasks.append(masks)
    
# Construct face boundary masks
    
graphFaceMasks = []

for edgeList in graphList:

    H = Graph(edgeList)
    faceMasks = []

    for boundary in H.face_bndy_list:

        mask = 0

        for label in boundary:
            mask ^= 1 << (abs(int(label)) - 1)

        faceMasks.append(mask)

    graphFaceMasks.append(faceMasks)
    
#-----------------------------------------------------------------------------#

for numCyc in range(1, (numVert // 4) + 2):

    # Create arrays for COO matrix, recording edge site used
    
    src, tgt, movePerm, edges = [], [], [], []

    # Create appropriate seed graph for |V|; use G later as proxy graph to access
    # Graph functions
    
    print(f'\nCreating seed graph for num of cycles = {numCyc}')
    G = Graph.create_prism(numVert // 2)
    
    for graphNum, edgeList in enumerate(graphList):
        edgeMap = G.is_isomorphic(Graph(edgeList))
        
        if isinstance(edgeMap, np.ndarray):
            break
    
    else:
        raise ValueError("Prism graph not found in base graph list")
    
    # Create list of edges in numCyc faces of prism graph. Since numCyc > 0, then
    # we will always include the face with lowest labels; for numCyc = 2, include
    # its neighbor as well. For numCyc > 2, iteratively find the remaining cycles.
    
    seedState = int('0b10111', 2)          # Edges 0, 1, 2, 4
    seedState |= (graphNum << numEdges)    # Add graph ID at front of binary rep
    
    if numCyc > 1:
        seedState ^= int('0b1101001', 2)   # Edges 0, 3, 5, 6
        
        for iii in range(numCyc - 2):       # Edges [5, 7, 8, 9] + 3i
            for baseEdge in [5, 7, 8, 9]:
                seedState ^= (1 << ((baseEdge + 3 * iii) % numEdges))
            
    seedState = permute_parity_state(seedState, edgeMap, numEdges)
    seedState = find_min_parity_state(seedState, grpElem[grpPtr[graphNum] : grpPtr[graphNum + 1]], \
                                      numEdges)
    
    graphSet = set([seedState])
    stateQueue = deque([seedState])
    
    #-----------------------------------------------------------------------------#
    
    # Main loop: use BFS search to go through Pachner graph, finding all states,
    # along with linking information
    
    while stateQueue:
        currGraphState = stateQueue.popleft()
        currGraphNum, currGraphBits = decode_parity_state(currGraphState, numEdges)
        currSymGrp = grpElem[grpPtr[currGraphNum] : grpPtr[currGraphNum + 1]]

        # Find all non-isomorphic edges under graph symmmetries preserving edge
        # parities, try 2-2 move on each
        
        nonIsoEdges = G.find_noniso_edges(mask_type = 'parity', bitmask = currGraphBits, \
                                          sym_grp = currSymGrp)
        
        for edgeLabel in nonIsoEdges:
            
            # Only edges giving valid 2-2 moves are in pachnerDict
            
            if edgeLabel not in pachnerDict[currGraphNum]:
                continue
            
            # Pre-calculated information for current graph, edge
                
            transition = pachnerDict[currGraphNum][edgeLabel]
            
            tgtGraphNum = transition['new_graph_num']
            nextGraphState = encode_parity_state(tgtGraphNum, currGraphBits, numEdges)
            moveParityState = permute_parity_state(nextGraphState, transition['move_perm'], numEdges)
            
            moveEdge = transition['move_edge_idx']
                    
            startSum = sum((moveParityState >> int(label)) & 1 for label in transition['start_edge_info'])
            endSum = sum((moveParityState >> int(label)) & 1 for label in transition['end_edge_info'])
            
            # startSum, endSum must both have same parity, or else there is an
            # inconsistency in the parity choices; if so, the this parity must be
            # the choice for new edge, to have each sum = 0 mod 2.
            
            if (startSum % 2) != (endSum % 2):
                raise ValueError(f"Inconsistent parity sums at vertices : graph {transition['new_graph_num']}, bitmask : {moveParityState}")
                
            if (startSum % 2) == 0:
                moveParityState &= ~(1 << int(moveEdge))
            else:
                moveParityState |= (1 << int(moveEdge))
                        
            # Find minimal state bitmask by using graph symmetries, then add this
            # to list if not already there
            
            tgtSymGrp = grpElem[grpPtr[tgtGraphNum] : grpPtr[tgtGraphNum + 1]]
            
            minState, minPerm = find_min_parity_state(moveParityState, tgtSymGrp, \
                                                  numEdges, return_perm = True)
                                                  
            finalPerm = compose_signed_perm(transition['move_perm'], minPerm)
            
            if minState not in graphSet:
                stateQueue.append(minState)
                graphSet.add(minState)
                
            src.append(currGraphState)
            tgt.append(minState)
            movePerm.append(finalPerm)
            edges.append(edgeLabel)
    
    # Current list of states is unsorted, so need to (1) sort src list, (2) match
    # bitmasks to state indices in sorted list, then (3) match other results to
    # this sorting
    
    stateArray = np.array(sorted(graphSet), dtype = np.uint64)
    
    srcArray = np.asarray(src, dtype = np.uint64)
    tgtArray = np.asarray(tgt, dtype = np.uint64)
    edgeArray = np.asarray(edges, dtype = np.uint8)
    
    row = np.searchsorted(stateArray, srcArray)
    col = np.searchsorted(stateArray, tgtArray)
    
    # Verify that every state was found
    
    assert np.array_equal(stateArray[row], srcArray)
    assert np.array_equal(stateArray[col], tgtArray)
    
    # Sort primarily by row, secondarily by edge
    
    order = np.lexsort((edgeArray, row))
    
    row = row[order]
    col = col[order]
    
    # Apply the same permutation to transition information
    
    movePermArray = np.asarray(movePerm, dtype = np.int8)[order]
    edgeArray = edgeArray[order]
        
    #-------------------------------------------------------------------------#
    # TESTS
    #-------------------------------------------------------------------------#
    
    numStates = len(stateArray)
    numTransitions = len(row)
    
    # Verify dimensions of transition arrays
    
    assert len(col) == numTransitions
    assert len(edgeArray) == numTransitions
    assert movePermArray.shape == (numTransitions, numEdges)
    
    # Check even-parity condition for every state
    
    for state in stateArray:
    
        graphNum, parityBits = decode_parity_state(state, numEdges)
    
        assert graphNum < numGraph
    
        assert checkParity(parityBits, vertexMasks[graphNum]), \
            f'Even-parity violation in state {state}'
    
    # Check adjacency symmetry
    
    A = coo_matrix(
        (np.ones(numTransitions, dtype=np.int64), (row, col)),
        shape=(numStates, numStates)
    ).tocsr()
    
    assert (A.sign() != A.T.sign()).nnz == 0, \
        'Asymmetric adjacency support'
    
    # Verify parity transport for each transition
    
    badTransitions = []
    
    for k in range(numTransitions):
    
        srcBits = int(stateArray[row[k]]) & edgeMask
        tgtBits = int(stateArray[col[k]]) & edgeMask
    
        perm = movePermArray[k]
        srcEdge = int(edgeArray[k])
    
        tgtEdge = abs(int(perm[srcEdge])) - 1
    
        # Transport source parities to target edge labels
    
        permBits = permute_parity_bits(srcBits, perm, numEdges)
    
        # Only the transformed edge may change its parity
    
        diff = tgtBits ^ int(permBits)
    
        if diff not in (0, 1 << tgtEdge):
            badTransitions.append(k)
    
    print(f'Total states: {numStates}')
    print(f'Total transitions: {numTransitions}')
    print(f'Invalid transitions: {len(badTransitions)}')
    
    assert not badTransitions, 'Invalid parity transport'
    
    assert numStates - 1 <= np.iinfo(np.uint32).max
    
    # Verify completeness of parity state enumeration

    expectedStates = set()
    
    for graphNum, faceMasks in enumerate(graphFaceMasks):
    
        symGrp = grpElem[
            grpPtr[graphNum]:grpPtr[graphNum + 1]
        ]
    
        for faces in combinations(faceMasks, numCyc):
    
            parityBits = reduce(xor, faces, 0)
    
            state = encode_parity_state(
                graphNum, parityBits, numEdges
            )
    
            minState = find_min_parity_state(
                state, symGrp, numEdges
            )
    
            expectedStates.add(int(minState))

    # Compare independently generated state sets
    
    missingStates = expectedStates - graphSet
    extraStates = graphSet - expectedStates
    
    print(f'Expected states: {len(expectedStates)}')
    print(f'Missing states:  {len(missingStates)}')
    print(f'Extra states:    {len(extraStates)}')
    
    assert not missingStates
    assert not extraStates
    
    # Save parity state bitmasks to file for later use

    np.savez_compressed(
        f'../data/V={numVert}-cyc={numCyc}-Pachner-graph-parity.npz',
            states = stateArray,
            matrix_row = row.astype(np.uint32),
            matrix_col = col.astype(np.uint32),
            move_perm = movePermArray,
            move_edge = edgeArray
    )
    
    #-------------------------------------------------------------------------#