package ort

import (
	"fmt"
	"unsafe"
)

// EPAssignedNode describes one graph node assigned to an execution provider in
// the pre-optimization EP assignment snapshot returned by ONNX Runtime.
type EPAssignedNode struct {
	Name         string
	Domain       string
	OperatorType string
}

// EPAssignedSubgraph groups nodes assigned to one execution provider.
type EPAssignedSubgraph struct {
	EPName string
	Nodes  []EPAssignedNode
}

// EPGraphAssignmentInfo returns the execution-provider assignment snapshot for
// the session. The caller must have enabled
// "session.record_ep_graph_assignment_info" = "1" in the session options
// before creating the session. Requires ONNX Runtime 1.24+ (API version 24).
func (s *Session) EPGraphAssignmentInfo() ([]EPAssignedSubgraph, error) {
	if err := s.valid(); err != nil {
		return nil, fmt.Errorf("EPGraphAssignmentInfo: %w", err)
	}
	f := s.engine.funcs
	if f.sessionGetEpGraphAssignmentInfo == nil || f.epAssignedSubgraphGetEpName == nil ||
		f.epAssignedSubgraphGetNodes == nil || f.epAssignedNodeGetName == nil ||
		f.epAssignedNodeGetDomain == nil || f.epAssignedNodeGetOperatorType == nil {
		return nil, fmt.Errorf("EPGraphAssignmentInfo requires ONNX Runtime 1.24+ (current API version: %d)", s.engine.version)
	}
	var subgraphPtrs *unsafe.Pointer
	var nSubgraphs uintptr
	if err := s.engine.checkStatus(f.sessionGetEpGraphAssignmentInfo(s.handle, &subgraphPtrs, &nSubgraphs)); err != nil {
		return nil, fmt.Errorf("EPGraphAssignmentInfo: %w", err)
	}
	if nSubgraphs == 0 {
		return nil, nil
	}
	if subgraphPtrs == nil {
		return nil, fmt.Errorf("EPGraphAssignmentInfo: ORT returned nil subgraph array for %d subgraphs", nSubgraphs)
	}
	rawSubgraphs := unsafe.Slice(subgraphPtrs, int(nSubgraphs))
	out := make([]EPAssignedSubgraph, 0, len(rawSubgraphs))
	for _, sg := range rawSubgraphs {
		if sg == nil {
			return nil, fmt.Errorf("EPGraphAssignmentInfo: nil subgraph handle")
		}
		var epNamePtr *byte
		if err := s.engine.checkStatus(f.epAssignedSubgraphGetEpName(sg, &epNamePtr)); err != nil {
			return nil, fmt.Errorf("EPGraphAssignmentInfo: get EP name: %w", err)
		}
		epName := ""
		if epNamePtr != nil {
			epName = cStringToString(epNamePtr)
		}
		var nodePtrs *unsafe.Pointer
		var nNodes uintptr
		if err := s.engine.checkStatus(f.epAssignedSubgraphGetNodes(sg, &nodePtrs, &nNodes)); err != nil {
			return nil, fmt.Errorf("EPGraphAssignmentInfo: %s get nodes: %w", epName, err)
		}
		nodes := make([]EPAssignedNode, 0, int(nNodes))
		if nNodes > 0 {
			if nodePtrs == nil {
				return nil, fmt.Errorf("EPGraphAssignmentInfo: %s returned nil node array for %d nodes", epName, nNodes)
			}
			rawNodes := unsafe.Slice(nodePtrs, int(nNodes))
			for _, np := range rawNodes {
				if np == nil {
					return nil, fmt.Errorf("EPGraphAssignmentInfo: %s contains nil node handle", epName)
				}
				node, err := s.epAssignedNode(np)
				if err != nil {
					return nil, err
				}
				nodes = append(nodes, node)
			}
		}
		out = append(out, EPAssignedSubgraph{EPName: epName, Nodes: nodes})
	}
	return out, nil
}

func (s *Session) epAssignedNode(nodePtr unsafe.Pointer) (EPAssignedNode, error) {
	f := s.engine.funcs
	get := func(fn func(unsafe.Pointer, **byte) StatusHandle, field string) (string, error) {
		if fn == nil {
			return "", fmt.Errorf("EPGraphAssignmentInfo: node %s: unavailable in this ONNX Runtime build", field)
		}
		var p *byte
		if err := s.engine.checkStatus(fn(nodePtr, &p)); err != nil {
			return "", fmt.Errorf("EPGraphAssignmentInfo: node %s: %w", field, err)
		}
		if p == nil {
			return "", nil
		}
		return cStringToString(p), nil
	}
	name, err := get(f.epAssignedNodeGetName, "name")
	if err != nil {
		return EPAssignedNode{}, err
	}
	domain, err := get(f.epAssignedNodeGetDomain, "domain")
	if err != nil {
		return EPAssignedNode{}, err
	}
	opType, err := get(f.epAssignedNodeGetOperatorType, "operator_type")
	if err != nil {
		return EPAssignedNode{}, err
	}
	return EPAssignedNode{Name: name, Domain: domain, OperatorType: opType}, nil
}
