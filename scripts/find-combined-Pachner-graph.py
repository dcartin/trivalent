# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 09:11:14 2026

@author: cartin
"""

import numpy as np

from collections import deque
from trivalent import Graph, decode_combined_state, encode_combined_bits_state, \
    encode_combined_state, find_min_combined_state, permute_combined_state
    
from scipy.sparse import coo_matrix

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

def checkNSS(orientBits, masks):
    """
        Check the no-source/sink condition at every vertex.
    """

    orientBits = int(orientBits)

    return all(
        ((orientBits & outMask) |
         (~orientBits & inMask)).bit_count() in (1, 2)
        for outMask, inMask in masks
    )
   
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

numVert = 10
numEdges = 3 * numVert // 2

print(f'V = {numVert}')

edgeMask = (1 << numEdges) - 1
combinedMask = (1 << (2 * numEdges)) - 1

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
assert 0 < numEdges <= 32
assert numGraph <= (1 << (64 - 2 * numEdges))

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
                startEdgeInfo.append((edgeLabel, 0))
            elif v == start:
                startEdgeInfo.append((edgeLabel, 1))
        
            if u == end:
                endEdgeInfo.append((edgeLabel, 1))
            elif v == end:
                endEdgeInfo.append((edgeLabel, 0))
                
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
graphOrientMasks = []

for edgeList in graphList:

    masks = [0] * numVert
    outMasks = [0] * numVert
    inMasks = [0] * numVert

    for edgeIdx, (u, v) in enumerate(edgeList):

        bit = 1 << edgeIdx

        masks[u] |= bit
        masks[v] |= bit

        outMasks[u] |= bit
        inMasks[v] |= bit

    vertexMasks.append(masks)
    graphOrientMasks.append(list(zip(outMasks, inMasks)))
    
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
        
    # Create list of edge orientations so they point as 2k -> 2k + 1, 2k -> 2k + 2,
    # 2k + 1 -> 2k + 3. Unlike parity case, here we need to set *every* edge
    # orientation appropriately; however, the edges with indices 1, 4 are those
    # that are "backwards" when the modular arithmetic is compared to the standard
    # form u < v for an edge (u, v), so change those accordingly.
    
    orientBits = edgeMask ^ (1 << 1) ^ (1 << 4)
    
    # Create list of edges in numCyc faces of prism graph. Since numCyc > 0, then
    # we will always include the face with lowest labels; for numCyc = 2, include
    # its neighbor as well. For numCyc > 2, iteratively find the remaining cycles.
    
    parityBits = int('0b10111', 2)          # Edges 0, 1, 2, 4
    
    if numCyc > 1:
        parityBits ^= int('0b1101001', 2)   # Edges 0, 3, 5, 6
        
        for iii in range(numCyc - 2):       # Edges [5, 7, 8, 9] + 3i
            for baseEdge in [5, 7, 8, 9]:
                parityBits ^= (1 << ((baseEdge + 3 * iii) % numEdges))
            
    seedState = encode_combined_state(graphNum, orientBits, parityBits, numEdges)
    seedState = permute_combined_state(seedState, edgeMap, numEdges)
    seedState = find_min_combined_state(seedState, grpElem[grpPtr[graphNum] : grpPtr[graphNum + 1]], \
                                      numEdges)
    
    graphSet = set([seedState])
    stateQueue = deque([seedState])
    
    #-----------------------------------------------------------------------------#
    
    # Main loop: use BFS search to go through Pachner graph, finding all states,
    # along with linking information
    
    while stateQueue:
        currGraphState = stateQueue.popleft()
        currGraphNum, currGraphBits = decode_combined_state(currGraphState, numEdges, separate = False)
        currSymGrp = grpElem[grpPtr[currGraphNum] : grpPtr[currGraphNum + 1]]

        # Find all non-isomorphic edges under graph symmmetries preserving edge
        # parities, try 2-2 move on each
        
        nonIsoEdges = G.find_noniso_edges(mask_type = 'combined', bitmask = currGraphBits, \
                                          sym_grp = currSymGrp)
        
        for edgeLabel in nonIsoEdges:
            
            # Only edges giving valid 2-2 moves are in pachnerDict
            
            if edgeLabel not in pachnerDict[currGraphNum]:
                continue
            
            # Pre-calculated information for current graph, edge
                
            transition = pachnerDict[currGraphNum][edgeLabel]
            
            tgtGraphNum = transition['new_graph_num']
            nextGraphState = encode_combined_bits_state(tgtGraphNum, currGraphBits, numEdges)
            moveState = permute_combined_state(nextGraphState, transition['move_perm'], numEdges)
            
            _, moveOrientBits, moveParityBits = decode_combined_state(moveState, numEdges)
            
            # Find new parity state ------------------------------------------#
            
            moveEdge = transition['move_edge_idx']
                    
            startSum = sum((moveParityBits >> int(label)) & 1 for label, _ in transition['start_edge_info'])
            endSum = sum((moveParityBits >> int(label)) & 1 for label, _ in transition['end_edge_info'])
            
            # startSum, endSum must both have same parity, or else there is an
            # inconsistency in the parity choices; if so, the this parity must be
            # the choice for new edge, to have each sum = 0 mod 2.
            
            if (startSum % 2) != (endSum % 2):
                raise ValueError(f"Inconsistent parity sums at vertices : graph {transition['new_graph_num']}, bitmask : {moveParityBits}")
                
            if (startSum % 2) == 0:
                moveParityBits &= ~(1 << int(moveEdge))
            else:
                moveParityBits |= (1 << int(moveEdge))
                
            # Find new orient state (two possibilities) ----------------------#
            
            # At each trivalent vertex, must have in-degree >= 1, out-degree >= 1
            
            startOutDeg, endInDeg = 0, 0
            
            for adjLabel, idx in transition['start_edge_info']:
                startOutDeg += (idx ^ ((moveOrientBits >> adjLabel) & 1))
                
            for adjLabel, idx in transition['end_edge_info']:
                endInDeg += (idx ^ ((moveOrientBits >> adjLabel) & 1))
                
            # Try each possibility for the new edge orientation; since both could
            # be consistent, add to queue, final list within this check
            
            tgtSymGrp = grpElem[grpPtr[tgtGraphNum] : grpPtr[tgtGraphNum + 1]]
                    
            if (startOutDeg != 2) and (endInDeg != 2):  # Orientation start -> end
                posOrientBits = moveOrientBits | (1 << moveEdge)
                posCombinedState = encode_combined_state(tgtGraphNum, posOrientBits, \
                                                         moveParityBits, numEdges)
                
                minState, minPerm = find_min_combined_state(posCombinedState, tgtSymGrp, \
                                                          numEdges, return_perm = True)
                
                if minState not in graphSet:
                    stateQueue.append(minState)
                    graphSet.add(minState)
                                              
                finalPerm = compose_signed_perm(transition['move_perm'], minPerm)
                    
                src.append(currGraphState)
                tgt.append(minState)
                movePerm.append(finalPerm)
                edges.append(edgeLabel)
                    
            if (startOutDeg != 0) and (endInDeg != 0):  # Orientation end -> start
                negOrientBits = moveOrientBits & ~(1 << moveEdge)
                negCombinedState = encode_combined_state(tgtGraphNum, negOrientBits, \
                                                         moveParityBits, numEdges)
                
                minState, minPerm = find_min_combined_state(negCombinedState, tgtSymGrp, \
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
    
    # Every transition should have a reverse

    A = coo_matrix(
        (np.ones(len(row), dtype=np.int64), (row, col)),
        shape=(numStates, numStates)
    ).tocsr()

    assert (A.sign() != A.T.sign()).nnz == 0

    # Check for transitions not consistent with src -> tgt permutation

    badTransitions = []

    for k in range(len(row)):

        srcState = int(stateArray[row[k]]) & combinedMask
        tgtState = int(stateArray[col[k]]) & combinedMask

        perm = movePermArray[k]
        srcEdge = int(edgeArray[k])

        tgtEdge = abs(int(perm[srcEdge])) - 1

        # Transport source edge decorations to target edge labels
        
        permState = permute_combined_state(srcState, perm, numEdges)

        # Identify edges whose edge decorations differ
        
        diff = tgtState ^ int(permState)

        # Only the transformed edge may differ, either in orientation or
        # parity bitmasks, or both
        
        allowedMask = ((1 << tgtEdge) | (1 << (tgtEdge + numEdges)))

        if diff & ~allowedMask:
            badTransitions.append(k)

    print(f'Total states: {numStates}')
    print(f'Total transitions: {len(row)}')
    print(f'Invalid transitions: {len(badTransitions)}')

    assert not badTransitions, 'Invalid transport'

    assert len(stateArray) - 1 <= np.iinfo(np.uint32).max
    
    # Verify dimensions of transition arrays
    
    assert len(col) == numTransitions
    assert len(edgeArray) == numTransitions
    assert movePermArray.shape == (numTransitions, numEdges)
    
    # Check NSS, even-parity conditions for every state
    
    for state in stateArray:
    
        graphNum, orientBits, parityBits = decode_combined_state(state, numEdges)
    
        assert graphNum < numGraph

        assert checkNSS(orientBits, graphOrientMasks[graphNum]), \
            f'NSS violation in state {state}'
    
        assert checkParity(parityBits, vertexMasks[graphNum]), \
            f'Even-parity violation in state {state}'
    
    assert numStates - 1 <= np.iinfo(np.uint32).max
    
    # Save parity state bitmasks to file for later use

    np.savez_compressed(
        f'../data/V={numVert}-cyc={numCyc}-Pachner-graph-combined.npz',
            states = stateArray,
            matrix_row = row.astype(np.uint32),
            matrix_col = col.astype(np.uint32),
            move_perm = movePermArray,
            move_edge = edgeArray
    )
    
    #-------------------------------------------------------------------------#