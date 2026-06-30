export const createEffects = (store) => {
    const handlersByType = new Map();

    const register = (actionType, handler) => {
        if (!handlersByType.has(actionType)) {
            handlersByType.set(actionType, []);
        }

        handlersByType.get(actionType).push(handler);
    };

    const dispatch = async (action) => {
        const previousState = store.getState();
        store.dispatch(action);
        const nextState = store.getState();

        const handlers = handlersByType.get(action.type) ?? [];
        for (const handler of handlers) {
            await handler({
                action,
                previousState,
                nextState,
                dispatch,
                getState: store.getState
            });
        }

        return action;
    };

    return {
        register,
        dispatch,
        getState: store.getState,
        subscribe: store.subscribe
    };
};
