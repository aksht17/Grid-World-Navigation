import numpy as np

def simulator(N, loc_pred, loc_prey, action):
    # Copy to avoid mutating the original arrays/lists
    loc_pred = list(loc_pred).copy()
    loc_prey = list(loc_prey).copy()
    reward = 0
    possibilities = [(0,0), (0,1), (0,-1), (1,0), (-1,0)]
    
    # 1. PREDATOR MOVE
    # The predator attempts to move according to the chosen action
    for i in range(2):
        if loc_pred[i] + action[i] > 0 and loc_pred[i] + action[i] <= N:
            loc_pred[i] += action[i]
    valid_prey_moves = []
    for dir_ in possibilities:
        nx = loc_prey[0] + dir_[0]
        ny = loc_prey[1] + dir_[1]
        if 0 < nx <= N and 0 < ny <= N:
            valid_prey_moves.append([nx, ny])
    chosen_move_idx = np.random.choice(len(valid_prey_moves))
    loc_prey[0], loc_prey[1] = valid_prey_moves[chosen_move_idx]
    if loc_prey[0] == loc_pred[0] and loc_prey[1] == loc_pred[1]:
        reward = 1
        valid_respawns = []
        for r in range(1, N+1):
            for c in range(1, N+1):
                if r != loc_pred[0] or c != loc_pred[1]:
                    valid_respawns.append([r, c])
                    
        respawn_idx = np.random.choice(len(valid_respawns))
        loc_prey[0], loc_prey[1] = valid_respawns[respawn_idx]
        
    return (loc_pred, loc_prey, reward)