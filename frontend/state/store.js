export const createStore = (reducer, initialState) => {
    let state = initialState;
    const subscribers = new Set();

    const getState = () => state;

    const dispatch = (action) => {
        state = reducer(state, action);
        subscribers.forEach((subscriber) => {
            subscriber(state, action);
        });
        return action;
    };

    const subscribe = (subscriber) => {
        subscribers.add(subscriber);
        return () => {
            subscribers.delete(subscriber);
        };
    };

    return {
        getState,
        dispatch,
        subscribe
    };
};
