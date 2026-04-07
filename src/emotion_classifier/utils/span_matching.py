
def _span_matching(s_string, sentence_tok_seq, q_string):
    ## these are token indices for both: sentence_tok_seq and span_token_seq
    window_size = len(q_string)
    l, r = -1,-1
    char_start = s_string.find(q_string)          # Index 6
    if char_start == -1:
        return -1, -1
    char_end = char_start + window_size - 1
    l = sentence_tok_seq.char_to_token(0, char_start)    
    r = sentence_tok_seq.char_to_token(0, char_end)
    if l is None or r is None:
        return -1, -1
    return l, r

def _check_match(l, r):
    match = False
    if l>-1 and r>-1:
        return not match
    return match

def match_span_indices(s_string, tokenized_output, q_string):
    # check if the first attempt matches
       
    l, r = _span_matching(s_string, tokenized_output, q_string)
    if _check_match(l, r):
        return (l, r)
    
    stop_l = False
    stop_r = False
    
    l_pruned_l, l_pruned_r = -1, -1
    r_pruned_l, r_pruned_r = -1, -1

    q_string_words = q_string.split()
    for w_size in range(1, len(q_string_words)):
        right_prun_idx = len(q_string_words) - w_size
        r_pruned_span = " ".join(q_string_words[:right_prun_idx])
        l_pruned_span = " ".join(q_string_words[w_size:])
        
        if not stop_l:
            l_pruned_l, l_pruned_r = _span_matching(s_string, tokenized_output, l_pruned_span)

            if _check_match(l_pruned_l, l_pruned_r):
                stop_l = True
        
        if not stop_r:
            r_pruned_l, r_pruned_r = _span_matching(s_string, tokenized_output, r_pruned_span)
            
            if _check_match(r_pruned_l, r_pruned_r):
                stop_r = True
                
        if stop_r and stop_l:
            break
    
    if stop_l and stop_r:
        return l_pruned_l, l_pruned_r, r_pruned_l, r_pruned_r
    

    elif stop_l is True and stop_r is False:    
        return l_pruned_l, l_pruned_r
    
    elif stop_l is False and stop_r is True:
        return r_pruned_l, r_pruned_r

    else:
        return -1, -1



def span_to_sentence_fetch(sentence, sentence_tokenizer_op, uoc_annotations):
    label_dicts = []
    node_index_maps = []
    for uoc in uoc_annotations:
        hs = uoc['isHeldBy']['hasSpan']
        sp = uoc['conveysSentiment']['hasPolarity']
        se = uoc['conveysSentiment']['hasExpression']
        te = uoc['expressedOnTarget']['hasEntity']
        at = uoc['expressedOnTarget']['embodiesAspect']['hasTerm']
        q  = uoc['hasQualifier']['hasSpan']
        
        index_dict = {}
        label_dict = {
            'hspan': hs,
            'spol': sp,
            'sexp': se,
            'tent': te,
            'aterm': at,
            'q': q
        }        
        for k, v in label_dict.items():
            if v is None:
                index_dict[k] = []
                continue
            if k=='spol':
                index_dict[k] = v
                continue
            
            indices = match_span_indices(sentence, sentence_tokenizer_op, v)
            ordered_indices = []
            if len(indices)==4:
                l1, r1, l2, r2 = indices
                ordered_indices = [[l2, r2], [l1, r1]]
            elif len(indices) == 2:
                l1, r1 = indices
                ordered_indices = [[l1, r1]]
            
            ## filter out all -1 spans
            index_dict[k] = [[l, r] for l, r in ordered_indices if l!=-1 and r!=-1]

        label_dicts.append(label_dict)
        node_index_maps.append(index_dict)
    return label_dicts, node_index_maps
    